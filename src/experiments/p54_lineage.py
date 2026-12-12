"""P54 grouped cross-fitting, scoped row access and provenance checks."""

from __future__ import annotations

import re
from graphlib import TopologicalSorter
from types import MappingProxyType
from typing import Mapping, Sequence

_GROUPS = {
    "A": ("user1", "user2", "user9", "user18"),
    "B": ("user3", "user8", "user19", "user21"),
    "C": ("user5", "user16", "user20", "user22"),
    "V": ("user6", "user7"),
}
_BASE = {"A": "BC_to_A", "B": "AC_to_B", "C": "AB_to_C", "V": "ABC_to_V"}
_GROUP_TRAINING = {
    "A": ("B_to_C", "C_to_B"),
    "B": ("A_to_C", "C_to_A"),
    "C": ("A_to_B", "B_to_A"),
    "V": ("BC_to_A", "AC_to_B", "AB_to_C"),
}
_BANKS = frozenset(_BASE.values()).union(*_GROUP_TRAINING.values())
_SOURCES = frozenset(bank.split("_to_")[0] for bank in _BANKS)
_AVAILABILITY = ("ir_available", "depth_available", "skeleton_available", "imu_available")
_ROW_FIELDS = ("sample_id", "user_id", *_AVAILABILITY)
_LEARNING = (
    "fit_users",
    "normalization_users",
    "selection_users",
    "calibration_users",
    "adaptation_users",
)
_NODE_FIELDS = frozenset(("role", "origin", "parents", "predict_users", *_LEARNING))
_DERIVED = {"ancestor_supervised_users", "ancestor_users_by_role"}
_NAMED_ROLES = {
    **{bank: "bank" for bank in _BANKS},
    **{f"group_{target}": "group" for target in _BASE},
    **{f"proposal_{target}": "proposal" for target in _BASE},
}


def _users(blocks: str) -> frozenset[str]:
    return frozenset(user for block in blocks for user in _GROUPS[block])


def _ordered(users) -> list[str]:
    return sorted(users, key=lambda user: int(user[4:]))


def _unique(values, field: str) -> frozenset[str]:
    if not isinstance(values, (list, tuple, set, frozenset)) or any(
        type(u) is not str for u in values
    ):
        raise ValueError(f"invalid {field}")
    result = frozenset(values)
    if len(result) != len(values):
        raise ValueError(f"duplicate {field}")
    return result


def _validate_folds(folds) -> None:
    if len(folds) != 3 or {f.get("id") for f in folds} != {"A", "B", "C"}:
        raise ValueError("expected folds A, B, C")
    for fold in folds:
        held = _users(fold["id"])
        if (
            _unique(fold.get("held_users"), "fold held_users") != held
            or _unique(fold.get("fit_users"), "fold fit_users") != _users("ABC") - held
        ):
            raise ValueError("P54 fold membership drift")


def rules(folds: Sequence[Mapping]) -> dict:
    """Return the deterministic, JSON-safe policy for protocol/lineage_rules.json."""
    _validate_folds(folds)
    banks = {}
    for bank in sorted(_BANKS):
        source, target = bank.split("_to_")
        banks[bank] = {
            "fit_users": _ordered(_users(source)),
            "predict_users": _ordered(_users(target)),
        }
    return {
        "schema_version": 1,
        "base": dict(_BASE),
        "banks": banks,
        "group_training": {k: list(v) for k, v in _GROUP_TRAINING.items()},
        "supervision_fields": list(_LEARNING),
        "roles": dict(sorted(_NAMED_ROLES.items())),
        "public_assets_require_sha256": True,
        "public_holder_users_are_supervision": False,
        "predict_view_fields": list(_ROW_FIELDS),
        "validation_prediction_requires": "parameters_locked",
        "validation_labels": "scorer_only",
    }


def _public_rows(rows, population, seen_ids):
    clean = []
    for row in rows:
        public = {k: row.get(k) for k in _ROW_FIELDS}
        sid = public["sample_id"]
        if (
            any(type(v) is not str for v in public.values())
            or not re.fullmatch(r"[0-9a-f]{64}", sid)
            or sid in seen_ids
            or any(public[key] not in {"0", "1"} for key in _AVAILABILITY)
        ):
            raise ValueError("invalid public row or duplicate opaque ID")
        seen_ids.add(sid)
        clean.append(MappingProxyType(public))
    if {row["user_id"] for row in clean} != population:
        raise ValueError("public row population mismatch")
    return tuple(clean)


class Access:
    """Dispatcher-side index over verified manifests. Hand only row slices to workers.

    Validate the optional V index for disjointness, then discard it. The T1/T2
    dispatcher has no validation forwarding mode.
    """

    def __init__(self, folds, train_rows, validation_rows=()):
        _validate_folds(folds)
        seen_ids = set()
        self._train = _public_rows(train_rows, _users("ABC"), seen_ids)
        if validation_rows:
            _public_rows(validation_rows, _users("V"), seen_ids)

    def fit_users(self, source: str, users=None) -> frozenset[str]:
        if type(source) is not str or source not in _SOURCES:
            raise ValueError("invalid fit source")
        pool = _users(source)
        requested = pool if users is None else _unique(users, "fit users")
        if not requested or not requested <= pool or (len(source) > 1 and requested != pool):
            raise ValueError("unauthorized fit users")
        return requested

    def predict_users(self, source: str, target: str) -> frozenset[str]:
        if (
            type(source) is not str
            or type(target) is not str
            or target == "V"
            or f"{source}_to_{target}" not in _BANKS
        ):
            raise ValueError("unauthorized prediction direction")
        return _users(target)

    def fit_rows(self, source: str, users=None) -> tuple[Mapping[str, str], ...]:
        allowed = self.fit_users(source, users)
        return tuple(row for row in self._train if row["user_id"] in allowed)

    def predict_rows(self, source: str, target: str) -> tuple[Mapping[str, str], ...]:
        allowed = self.predict_users(source, target)
        return tuple(row for row in self._train if row["user_id"] in allowed)


def _validate_declaration(key, node, public_assets):
    public = node["role"] == "public"
    fields = _NODE_FIELDS | {"sha256", "holder_users"} if public else _NODE_FIELDS
    if set(node) - _DERIVED != fields or node["origin"] != ("public" if public else "p54"):
        raise ValueError(f"invalid lineage fields or origin for {key}")
    if public:
        holders = _unique(node["holder_users"], "holder_users")
        digest = node["sha256"]
        trusted = public_assets.get(key)
        if (
            not isinstance(trusted, Mapping)
            or not holders <= _users("ABCV")
            or type(digest) is not str
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or trusted.get("sha256") != digest
            or trusted.get("usage") != ("rows" if holders else "initializer")
            or _unique(trusted.get("holder_users"), "trusted holders") != holders
        ):
            raise ValueError(f"unapproved public asset {key}")
    for field in _LEARNING:
        if not _unique(node[field], field) <= _users("ABC"):
            raise ValueError(f"non-training {field} at {key}")


def _dependencies(nodes):
    links = {}
    for key, node in nodes.items():
        role = node.get("role")
        allowed = {_NAMED_ROLES[key]} if key in _NAMED_ROLES else {"fit", "public"}
        if role not in allowed:
            raise ValueError(f"invalid role for {key}")
        parents = _unique(node.get("parents"), "parents")
        if not parents <= nodes.keys() or bool(parents) != (role != "public"):
            raise ValueError(f"missing or unexpected parent for {key}")
        if role == "group" and parents != set(_GROUP_TRAINING[key[-1]]):
            raise ValueError(f"wrong group training banks for {key}")
        if role == "proposal" and parents != {_BASE[key[-1]], f"group_{key[-1]}"}:
            raise ValueError(f"wrong proposal parents for {key}")
        links[key] = node["parents"]
    return links


def _validate_scope(key, node, parents, supervised):
    role = node["role"]
    fit = frozenset(node["fit_users"])
    predict = _unique(node["predict_users"], "predict_users")
    if role in {"public", "bank", "proposal"} and any(node[k] for k in _LEARNING):
        raise ValueError(f"unexpected direct supervision at {key}")
    if role not in {"bank", "proposal"} and predict:
        raise ValueError(f"unexpected prediction at {key}")
    if role == "public":
        return
    if role in {"bank", "proposal"}:
        bank = key if role == "bank" else _BASE[key[-1]]
        source, target = bank.split("_to_")
        if supervised != _users(source) or predict != _users(target):
            raise ValueError(f"prediction scope mismatch at {key}")
        if role == "bank" and (
            not all(p["role"] == "fit" for p in parents)
            or not any(set(p["fit_users"]) == supervised for p in parents)
        ):
            raise ValueError(f"missing source model at {key}")
        return

    if fit != supervised or not fit:
        raise ValueError(f"out-of-scope learning ancestor at {key}")
    if role == "group":
        if fit != _users("ABC") - _users(key[-1]):
            raise ValueError(f"group training scope mismatch at {key}")
        return

    if not any(fit == _users(s) or (len(s) == 1 and fit <= _users(s)) for s in _SOURCES):
        raise ValueError(f"noncanonical fit users at {key}")
    if not any(p["role"] != "public" or p["holder_users"] for p in parents):
        raise ValueError(f"model without population at {key}")
    for parent in parents:
        if parent["role"] == "public":
            if parent["holder_users"] and not fit <= set(parent["holder_users"]):
                raise ValueError(f"public inputs missing fit users at {key}")
        elif parent["role"] not in {"fit", "bank"} or not set(parent["predict_users"]) <= fit:
            raise ValueError(f"illegal fit input at {key}")


def audit(
    folds, nodes: Mapping[str, Mapping], target: str, *, public_assets: Mapping[str, Mapping]
) -> dict:
    """Audit a proposal DAG without opening inputs or granting any access.

    The caller supplies verified direct records and an independent mapping of
    public asset IDs to digests, holders and uses from Assets.training_assets().
    Only fit and group nodes can declare
    learning users. Bank and proposal IDs encode their prediction directions.
    Each returned closure includes the node's own direct users.
    """
    _validate_folds(folds)
    if target not in _BASE or f"proposal_{target}" not in nodes:
        raise ValueError("missing or invalid proposal")
    records = {}
    order = TopologicalSorter(_dependencies(nodes))
    for key in order.static_order():
        node = nodes[key]
        _validate_declaration(key, node, public_assets)
        parents = [records[name] for name in node["parents"]]
        closure = {}
        for field in _LEARNING:
            combined = set(node[field]).union(
                *(p["ancestor_users_by_role"][field] for p in parents)
            )
            closure[field] = _ordered(combined)
        supervised = frozenset().union(*closure.values())
        _validate_scope(key, node, parents, supervised)
        if (
            "ancestor_supervised_users" in node
            and _unique(node["ancestor_supervised_users"], key) != supervised
        ):
            raise ValueError(f"incorrect ancestor users at {key}")
        if "ancestor_users_by_role" in node and node["ancestor_users_by_role"] != closure:
            raise ValueError(f"incorrect ancestor roles at {key}")
        user_fields = (*_LEARNING, "predict_users", "holder_users")
        records[key] = {
            **node,
            "parents": list(node["parents"]),
            **{field: _ordered(node[field]) for field in user_fields if field in node},
            "ancestor_users_by_role": closure,
            "ancestor_supervised_users": _ordered(supervised),
        }
    return records
