"""P54 public population, fixed design search and dispatcher-only label partitioning."""

from __future__ import annotations

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .no_vote_types import canonical_hash

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT.parent / "_single_visual_processing_replication"
RUN = OLD / "outputs/teammate_single_teacher_fixed_split/fixed-split-single-teacher-v3-source-ops"
OUTPUT = ROOT / "outputs/p54_train12_oof_v1"
DESIGN = ROOT / "metadata/splits/P54_train12_folds.json"
CONFIG = ROOT / "configs/experiments/p54_oof.json"
MASKS = (
    "all",
    "ir",
    "motionS",
    "RF",
    "skeleton_cache",
    "thermal_input",
    "time",
    "common",
    "mix",
    "thermal_overlap",
)
FOLDS_SHA = "efd17c1cdcc13df3872fc54c873f3a9aaa2291a4ff89f8fcf1e1cc88d1ca091e"


def search(counts, users):
    """Enumerate each unordered partition once, fixing the lowest remaining member."""
    a = np.array([counts[k] for k in MASKS])
    if a.shape != (10, 12, 40) or a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError("invalid support tensor")
    required = np.arange(40) != 25
    blocks = {g: a[:, list(g)].sum(1) for g in combinations(range(12), 4)}
    best = None
    total = ir_ok = all_ok = 0
    for first in blocks:
        if first[0] != 0:
            continue
        rest = sorted(set(range(12)) - set(first))
        for tail in combinations(rest[1:], 3):
            second = (rest[0], *tail)
            groups = (first, second, tuple(sorted(set(rest) - set(second))))
            total += 1
            grid = np.stack([blocks[g] for g in groups])
            if not (grid[:, 1, required] > 0).all():
                continue
            ir_ok += 1
            if not (grid[:, :, required] > 0).all():
                continue
            all_ok += 1
            sizes = grid.sum(2)
            relative = np.ptp(sizes[:, :6], axis=0) / sizes[:, :6].sum(0)
            rank = (
                round(float(relative.max()), 10),
                int(np.ptp(sizes[:, 1])),
                int(np.ptp(sizes[:, 0])),
                groups,
            )
            if best is None or rank < best:
                best = rank
    if best is None:
        raise ValueError("no feasible split")
    return dict(
        evaluated=total,
        ir_feasible=ir_ok,
        all_feasible=all_ok,
        objective=list(best[:3]),
        held=[[users[i] for i in g] for g in best[3]],
    )


def compare_design(spec, counts, result):
    if canonical_hash(spec["counts_by_mask_user_class"]) != canonical_hash(counts):
        raise ValueError("observed support differs from P54")
    if (
        result["held"] != [f["held_users"] for f in spec["folds"]]
        or result["objective"] != spec["objective"]
        or [result[k] for k in ("evaluated", "ir_feasible", "all_feasible")]
        != [spec[k] for k in ("candidate_groups", "ir_feasible", "all_masks_feasible")]
    ):
        raise ValueError("fold optimization drift")
    for fold in spec["folds"]:
        for kind, minimum in (("fit", 2), ("held", 1)):
            indices = [spec["training_users"].index(n) for n in fold[kind + "_users"]]
            for key in MASKS:
                x = np.asarray(counts[key])[indices]
                if (
                    x.sum() != fold[kind + "_rows"][key]
                    or (x[:, np.arange(40) != 25] > 0).sum(0).min() < minimum
                    or np.flatnonzero(x.sum(0) == 0).tolist()
                    != fold["missing_" + kind + "_classes"][key]
                ):
                    raise ValueError("inconsistent fold coverage")


CONFIG_SHA = "1edff2a949a7f53ce7f332e24e60f6045b969cb5caa93cc7a6201031fb478c87"
PROTOCOL = RUN / "protocol"


def load_design(config=CONFIG):
    cfg = json.loads(config.read_bytes())
    if canonical_hash(cfg) != CONFIG_SHA:
        raise ValueError("P54 configuration drift")
    raw = DESIGN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != cfg["split_sha256"] or cfg["split_sha256"] != FOLDS_SHA:
        raise ValueError("P54 fold digest mismatch")
    spec = json.loads(raw)
    if (
        spec["base_commit"] != cfg["base_commit"]
        or spec["protocol"] != cfg["name"]
        or tuple(spec["required_mask_order"]) != MASKS
        or spec["class_ids"] != list(range(40))
    ):
        raise ValueError("inconsistent P54 inputs")
    return cfg, spec


class ReadGuard:
    """CPython open audit hook for the isolated preparation process only."""

    def __init__(self):
        self.blocked = self.training_reads = 0

    def __call__(self, event, args):
        if event != "open" or isinstance(args[0], int):
            return
        import os

        p = Path(os.fsdecode(args[0]).lower())
        if (
            any("final4" in piece or "private" == piece for piece in p.parts)
            or p.name == "manifest.csv"
            or "mapping" in p.name
            or (
                "label" in p.name
                and p.name != "train12_labels.csv"
                and p.suffix not in (".py", ".pyc")
            )
        ):
            self.blocked += 1
            raise PermissionError("forbidden P54 input")
        if p.name == "train12_labels.csv":
            self.training_reads += 1


def count_support(rows, labels, masks, users):
    ids = [row["sample_id"] for row in rows]
    if set(ids) != labels.keys() or len(ids) != len(labels):
        raise ValueError("training label ownership mismatch")
    y = np.array([labels[sid] for sid in ids])
    if y.dtype.kind not in "iu" or (y < 0).any() or (y >= 40).any():
        raise ValueError("invalid training class")
    u = [users.index(row["user_id"]) for row in rows]
    counts = {}
    for name in MASKS:
        bit = masks[name]
        if bit.shape != y.shape or bit.dtype != np.bool_:
            raise ValueError("mask shape or dtype mismatch")
        matrix = np.zeros((len(users), 40), dtype=int)
        np.add.at(matrix, (u, y), bit)
        counts[name] = matrix.tolist()
    return counts


def verified_inputs(spec):
    """The byte-locked design enumerates exactly eight legacy files. No ref traversal."""
    import io

    for name, digest in spec["input_sha256"].items():
        path = OLD / name
        if path.resolve(strict=True) != path:
            raise ValueError("unexpected substitution of a training input")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"P54 input drift: {path.name}")
        if path == PROTOCOL / "train12_labels.csv":
            records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            labels = {r["sample_id"]: int(r["class_id"]) for r in records}
            if len(records) != len(labels):
                raise ValueError("duplicate training labels")
    return labels


def coverage(rows, labels, masks, spec):
    counts = count_support(rows, labels, masks, spec["training_users"])
    result = search(counts, spec["training_users"])
    compare_design(spec, counts, result)
    owner = np.array([r["user_id"] for r in rows])
    y = np.array([labels[r["sample_id"]] for r in rows])
    summaries = {}
    for fold in spec["folds"]:
        held = np.isin(owner, fold["held_users"])
        fit_present = np.bincount(y[~held & masks["ir"]], minlength=40) > 0
        supported = held & masks["ir"] & fit_present[y]
        gate = int((supported & masks["time"]).sum())
        if (
            int(supported.sum()) != fold["held_supported_ir_rows"]
            or gate != fold["held_gate_calibration_ceiling"]
        ):
            raise ValueError("invalid calibration support")
        summaries[fold["id"]] = dict(
            supported_ir=int(supported.sum()),
            gate_ceiling=gate,
            fit_present_ir=fit_present.tolist(),
        )
        for user in fold["held_users"]:
            for key in ("ir", "RF"):
                authorized = held & (owner != user) & masks[key]
                missing = np.flatnonzero(np.bincount(y[authorized], minlength=40) == 0).tolist()
                if missing != spec["inner_single_user_exclusions"][user][key]:
                    raise ValueError("inner fold coverage drift")
    return dict(
        search=result,
        by_fold=summaries,
        counts_by_mask_user_class=counts,
        inner_single_user_exclusions=spec["inner_single_user_exclusions"],
        support_scope="training_stratification_only",
    )
