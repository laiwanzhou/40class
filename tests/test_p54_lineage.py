"""Synthetic fixtures only. No protocol files or labels are opened here."""

import json

import pytest


GROUPS = {
    "A": ["user1", "user2", "user9", "user18"],
    "B": ["user3", "user8", "user19", "user21"],
    "C": ["user5", "user16", "user20", "user22"],
}
V = ["user6", "user7"]


def users(source):
    return [user for group in source for user in GROUPS[group]]


@pytest.fixture
def folds():
    return [
        {"id": block, "held_users": users(block), "fit_users": users("ABC".replace(block, ""))}
        for block in GROUPS
    ]


def test_rules_round_trip_freezes_two_levels_of_cross_fitting(folds):
    from src.experiments.p54_lineage import rules

    policy = json.loads(json.dumps(rules(folds)))
    assert policy["group_training"] == {
        "A": ["B_to_C", "C_to_B"],
        "B": ["A_to_C", "C_to_A"],
        "C": ["A_to_B", "B_to_A"],
        "V": ["BC_to_A", "AC_to_B", "AB_to_C"],
    }
    assert policy["base"] == {"A": "BC_to_A", "B": "AC_to_B", "C": "AB_to_C", "V": "ABC_to_V"}
    assert len(policy["banks"]) == 10
    assert set(policy["banks"]["BC_to_A"]["fit_users"]) == set(users("BC"))
    assert policy["banks"]["ABC_to_V"]["predict_users"] == V
    assert policy["validation_prediction_requires"] == "parameters_locked"
    assert policy["validation_labels"] == "scorer_only"


@pytest.mark.parametrize(
    "change", ["held_overlap", "fit_overlap", "swapped", "missing", "duplicate", "validation"]
)
def test_folds_must_be_exact_frozen_complements(folds, change):
    from src.experiments.p54_lineage import rules

    if change == "held_overlap":
        folds[0]["held_users"][0] = "user3"
    elif change == "fit_overlap":
        folds[0]["fit_users"][0] = "user1"
    elif change == "swapped":
        folds[0]["id"], folds[1]["id"] = "B", "A"
    elif change == "missing":
        folds.pop()
    elif change == "duplicate":
        folds[2]["fit_users"].append("user1")
    else:
        folds[0]["fit_users"][0] = "user6"
    with pytest.raises(ValueError, match="fold"):
        rules(folds)


def rows(source):
    owners = V if source == "V" else users(source)
    return [
        {
            "sample_id": f"{int(user[4:]):064x}",
            "user_id": user,
            "ir_available": "1",
            "depth_available": "1",
            "skeleton_available": "0",
            "imu_available": "1",
            "ir_path": f"{user}/Watch_TV",
            "class_id": 25,
            "features": {"target_supported": True},
            "raw_sample_id": f"{user}_25",
        }
        for user in owners
    ]


def test_access_filters_to_approved_immutable_rows_in_original_order(folds):
    from src.experiments.p54_lineage import Access

    train = rows("ABC")
    index = Access(folds, train, rows("V"))
    train[4]["ir_available"] = "0"
    train[4]["user_id"] = "user1"
    fit = index.fit_rows("BC")
    assert [r["user_id"] for r in fit] == users("BC")
    assert fit[0] == {
        "sample_id": "0" * 63 + "3",
        "user_id": "user3",
        "ir_available": "1",
        "depth_available": "1",
        "skeleton_available": "0",
        "imu_available": "1",
    }
    assert isinstance(fit, tuple)
    with pytest.raises(TypeError):
        fit[0]["class_id"] = 25
    assert [r["user_id"] for r in index.predict_rows("BC", "A")] == users("A")
    assert index.predict_users("B", "C") == frozenset(users("C"))
    loo = users("B")[1:]
    assert index.fit_users("B", loo) == frozenset(loo)
    assert [r["user_id"] for r in index.fit_rows("B", loo[1:])] == loo[1:]


@pytest.mark.parametrize(
    "source, subset",
    [
        ("V", None),
        ("ABV", None),
        ("BA", None),
        ("", None),
        ("BC", ["user3"]),
        ("B", ["user1"]),
        ("A", ["user7"]),
        ("A", []),
        ("A", ["user1", "user1"]),
    ],
)
def test_fit_is_whole_source_or_nonempty_single_block_subset(folds, source, subset):
    from src.experiments.p54_lineage import Access

    index = Access(folds, rows("ABC"))
    with pytest.raises(ValueError, match="fit"):
        index.fit_rows(source, subset)


@pytest.mark.parametrize(
    "source,target",
    [
        ("A", "A"),
        ("AC", "A"),
        ("A", "BC"),
        ("B", "V"),
        ("ABC", "V"),
        ("V", "A"),
        ("CB", "A"),
        ("V", "V"),
        ("B", "out_of_scope"),
    ],
)
def test_prediction_needs_approved_direction_and_validation_stays_closed(folds, source, target):
    from src.experiments.p54_lineage import Access

    index = Access(folds, rows("ABC"), rows("V"))
    with pytest.raises(ValueError, match="predict"):
        index.predict_rows(source, target)


@pytest.mark.parametrize(
    "change",
    [
        "cross_population",
        "duplicate_id",
        "shared_id",
        "validation_train",
        "non_opaque",
        "availability",
        "missing_user",
        "unknown_user",
    ],
)
def test_no_untrusted_values_or_population_drift_in_access(folds, change):
    from src.experiments.p54_lineage import Access

    train, val = rows("ABC"), rows("V")
    if change == "cross_population":
        train.extend(val)
    elif change == "duplicate_id":
        train.append(train[1])
    elif change == "shared_id":
        val[0]["sample_id"] = train[1]["sample_id"]
    elif change == "validation_train":
        val[0]["user_id"] = "user1"
    elif change == "non_opaque":
        train[0]["sample_id"] = "user1/Watch_TV/25"
    elif change == "availability":
        train[0]["imu_available"] = "Watch_TV"
    elif change == "missing_user":
        train.pop()
    else:
        val[1]["user_id"] = "unknown"
    with pytest.raises(ValueError):
        Access(folds, train, val)


PUBLIC = {"features": {"sha256": "1" * 64, "holder_users": users("ABC") + V, "usage": "rows"}}


def node(role, *parents, fit="", predict="", **extras):
    return {
        "role": role,
        "origin": "p54",
        "parents": list(parents),
        "fit_users": users(fit),
        "predict_users": V if predict == "V" else users(predict),
        "normalization_users": [],
        "selection_users": [],
        "calibration_users": [],
        "adaptation_users": [],
        **extras,
    }


@pytest.fixture
def graph():
    return {
        "proposal_A": node("proposal", "BC_to_A", "group_A", predict="A"),
        "group_A": node("group", "B_to_C", "C_to_B", fit="BC", normalization_users=users("BC")),
        "BC_to_A": node("bank", "model_BC", predict="A"),
        "model_BC": node("fit", "B_to_C", "C_to_B", fit="BC", calibration_users=users("BC")),
        "B_to_C": node("bank", "model_B", predict="C"),
        "C_to_B": node("bank", "model_C", predict="B"),
        "model_B": node("fit", "features", fit="B", selection_users=users("B")),
        "model_C": node("fit", "stats_C", fit="C", adaptation_users=users("C")),
        "stats_C": node("fit", "features", fit="C", normalization_users=users("C")),
        "features": node(
            "public",
            origin="public",
            sha256=PUBLIC["features"]["sha256"],
            holder_users=users("ABC") + V,
        ),
    }


def test_cannot_reassign_public_holders_or_treat_receipt_as_rows(folds, graph):
    from src.experiments.p54_lineage import audit

    for updates in ({"holder_users": V}, {"usage": "metadata"}):
        lookup = {"features": {**PUBLIC["features"], **updates}}
        with pytest.raises(ValueError, match="unapproved"):
            audit(folds, graph, "A", public_assets=lookup)
    graph["features"]["holder_users"] = users("ABC")
    with pytest.raises(ValueError, match="unapproved"):
        audit(folds, graph, "A", public_assets=PUBLIC)


def test_global_public_initializer_is_not_a_population(folds, graph):
    from src.experiments.p54_lineage import audit

    graph["model_B"]["parents"].append("weights")
    graph["weights"] = node("public", origin="public", sha256="3" * 64, holder_users=[])
    trusted = {
        **PUBLIC,
        "weights": {"sha256": "3" * 64, "holder_users": [], "usage": "initializer"},
    }
    audit(folds, graph, "A", public_assets=trusted)
    graph["model_B"]["parents"] = ["weights"]
    with pytest.raises(ValueError):
        audit(folds, graph, "A", public_assets=trusted)


def test_audit_rebuilds_supervision_without_counting_raw_cache_owners(folds, graph):
    from src.experiments.p54_lineage import audit

    record = json.loads(json.dumps(audit(folds, graph, "A", public_assets=PUBLIC)))
    assert record["group_A"]["parents"] == ["B_to_C", "C_to_B"]
    assert set(record["features"]["holder_users"]) == set(users("ABC") + V)
    assert record["features"]["ancestor_supervised_users"] == []
    assert set(record["C_to_B"]["ancestor_supervised_users"]) == set(users("C"))
    proposal = record["proposal_A"]
    assert set(proposal["ancestor_supervised_users"]) == set(users("BC"))
    assert proposal["predict_users"] == users("A")
    assert set(proposal["ancestor_users_by_role"]["selection_users"]) == set(users("B"))
    assert set(proposal["ancestor_users_by_role"]["adaptation_users"]) == set(users("C"))
    assert set(proposal["ancestor_users_by_role"]["calibration_users"]) == set(users("BC"))


@pytest.mark.parametrize(
    "change", ["substitute", "missing", "cycle", "duplicate", "wrong_role", "orphan"]
)
def test_group_must_have_exact_two_inner_banks_and_complete_dag(folds, graph, change):
    from src.experiments.p54_lineage import audit

    if change == "substitute":
        graph["model_AC"] = node("fit", "features", fit="AC")
        graph["AC_to_B"] = node("bank", "model_AC", predict="B")
        graph["group_A"]["parents"][1] = "AC_to_B"
    elif change == "missing":
        del graph["stats_C"]
    elif change == "cycle":
        graph["stats_C"]["parents"] = ["model_C"]
    elif change == "duplicate":
        graph["group_A"]["parents"].append("C_to_B")
    elif change == "wrong_role":
        graph["C_to_B"]["role"] = "fit"
    else:
        graph["stats_C"]["parents"] = []
    with pytest.raises(ValueError):
        audit(folds, graph, "A", public_assets=PUBLIC)


def test_entire_expected_proposal_must_be_present(folds, graph):
    from src.experiments.p54_lineage import audit

    with pytest.raises(ValueError, match="proposal"):
        audit(folds, graph, "B", public_assets=PUBLIC)


@pytest.mark.parametrize(
    "field",
    [
        "fit_users",
        "normalization_users",
        "selection_users",
        "calibration_users",
        "adaptation_users",
    ],
)
@pytest.mark.parametrize("user", ["user1", "user3", "user7"])
def test_indirect_contamination_fails_even_if_leaf_users_look_clean(folds, graph, field, user):
    from src.experiments.p54_lineage import audit

    # user3 belongs to the outer training set BC but must not reach C→B.
    graph["stats_C"][field] = [*users("C"), user]
    graph["proposal_A"]["ancestor_supervised_users"] = users("BC")
    with pytest.raises(ValueError, match="stats_C|model_C|C_to_B"):
        audit(folds, graph, "A", public_assets=PUBLIC)


@pytest.mark.parametrize(
    "change",
    [
        "legacy",
        "unknown_role",
        "forged_raw",
        "learned_raw",
        "omitted_users",
        "renamed_stat",
        "leaf_declaration",
        "outside_holder",
    ],
)
def test_rejects_untrusted_legacy_and_forged_lineage(folds, graph, change):
    from src.experiments.p54_lineage import audit

    if change == "legacy":
        graph["stats_C"]["origin"] = "old_select"
    elif change == "unknown_role":
        graph["stats_C"]["role"] = "metadata"
    elif change == "forged_raw":
        graph["stats_C"] = node("public", origin="public", sha256="2" * 64, holder_users=users("C"))
    elif change == "learned_raw":
        graph["features"]["selection_users"] = ["user3"]
    elif change == "omitted_users":
        del graph["stats_C"]["selection_users"]
    elif change == "renamed_stat":
        graph["stats_C"]["extra_adaptation_users"] = ["user1"]
    elif change == "leaf_declaration":
        graph["proposal_A"]["ancestor_supervised_users"] = users("C")
    else:
        graph["features"]["holder_users"].append("outside")
    with pytest.raises(ValueError):
        audit(folds, graph, "A", public_assets=PUBLIC)


@pytest.mark.parametrize(
    "change",
    [
        "fit_overlap",
        "missing_model",
        "fit_predict",
        "wrong_target",
        "group_overlap",
        "proposal_fit",
        "validation_target",
        "train_on_held_inputs",
        "public_fit",
        "public_predict",
        "empty_fit",
        "owner_mismatch",
        "noncanonical_pool",
        "silent_leaf_swap",
    ],
)
def test_each_node_must_respect_its_own_role_and_user_boundary(folds, graph, change):
    from src.experiments.p54_lineage import audit

    if change == "fit_overlap":
        graph["model_C"]["fit_users"] = users("BC")
    elif change == "missing_model":
        graph["B_to_C"]["parents"] = ["features"]
    elif change == "fit_predict":
        graph["model_C"]["predict_users"] = users("A")
    elif change == "wrong_target":
        graph["C_to_B"]["predict_users"] = users("A")
    elif change == "group_overlap":
        graph["group_A"]["fit_users"] = users("ABC")
    elif change == "proposal_fit":
        graph["proposal_A"]["selection_users"] = users("B")
    elif change == "validation_target":
        graph["proposal_A"]["predict_users"] = V
    elif change == "train_on_held_inputs":
        graph["B_to_A"] = node("bank", "model_B", predict="A")
        graph["model_BC"]["parents"].append("B_to_A")
    elif change == "public_fit":
        graph["features"]["fit_users"] = users("C")
        graph["model_B"]["parents"] = ["other"]
        graph["other"] = node(
            "public", origin="public", sha256=PUBLIC["features"]["sha256"], holder_users=users("B")
        )
    elif change == "public_predict":
        graph["features"]["predict_users"] = V
    elif change == "empty_fit":
        graph["stats_C"] = node("fit", "features")
    elif change == "owner_mismatch":
        graph["features"]["holder_users"] = users("A")
    elif change == "noncanonical_pool":
        graph["model_BC"]["parents"].append("blended")
        graph["blended"] = node("fit", "features", fit_users=["user3", "user16"])
    else:
        graph["model_C"]["fit_users"] = users("B")
        graph["model_C"]["adaptation_users"] = users("B")
    with pytest.raises(ValueError):
        audit(folds, graph, "A", public_assets={**PUBLIC, "other": PUBLIC["features"]})


@pytest.mark.parametrize(
    "target, source, training",
    [
        ("A", "BC", ["B_to_C", "C_to_B"]),
        ("B", "AC", ["A_to_C", "C_to_A"]),
        ("C", "AB", ["A_to_B", "B_to_A"]),
        ("V", "ABC", ["BC_to_A", "AC_to_B", "AB_to_C"]),
    ],
)
def test_audit_round_trips_all_targets_without_granting_validation_access(
    folds, target, source, training
):
    from src.experiments.p54_lineage import audit

    graph = {
        "features": node(
            "public",
            origin="public",
            sha256=PUBLIC["features"]["sha256"],
            holder_users=users("ABC") + V,
        ),
        f"group_{target}": node("group", *training, fit=source),
        f"proposal_{target}": node(
            "proposal", f"{source}_to_{target}", f"group_{target}", predict=target
        ),
    }
    for name in [f"{source}_to_{target}", *training]:
        pool, destination = name.split("_to_")
        graph[f"model_{pool}"] = node("fit", "features", fit=pool)
        graph[name] = node("bank", f"model_{pool}", predict=destination)
    record = audit(folds, graph, target, public_assets=PUBLIC)
    assert set(record[f"proposal_{target}"]["ancestor_supervised_users"]) == set(users(source))
    assert audit(folds, json.loads(json.dumps(record)), target, public_assets=PUBLIC) == record
    graph[f"model_{source}"]["fit_users"].append("user7")
    assert set(record[f"model_{source}"]["fit_users"]) == set(users(source))


def test_persisted_rules_describe_the_audit_contract(folds):
    from src.experiments.p54_lineage import rules

    policy = rules(folds)
    assert policy["supervision_fields"] == [
        "fit_users",
        "normalization_users",
        "selection_users",
        "calibration_users",
        "adaptation_users",
    ]
    assert policy["roles"]["B_to_C"] == "bank"
    assert policy["roles"]["group_A"] == "group"
    assert policy["roles"]["proposal_V"] == "proposal"
    assert policy["public_assets_require_sha256"] is True
    assert policy["public_holder_users_are_supervision"] is False
    assert policy["predict_view_fields"] == [
        "sample_id",
        "user_id",
        "ir_available",
        "depth_available",
        "skeleton_available",
        "imu_available",
    ]
