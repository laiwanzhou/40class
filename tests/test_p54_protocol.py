"""The contract can be checked without the old experiment or private files."""

import json
from pathlib import Path
import numpy as np
import pytest

DESIGN = Path(__file__).resolve().parents[1] / "metadata/splits/P54_train12_folds.json"


def test_search_reproduces_locked_balanced_folds():
    from src.experiments.p54_protocol import search, compare_design

    spec = json.loads(DESIGN.read_text(encoding="utf8"))
    counts = spec["counts_by_mask_user_class"]
    result = search(counts, spec["training_users"])
    assert result["evaluated"] == 5775
    assert result["ir_feasible"] == 536
    assert result["all_feasible"] == 263
    assert result["held"] == [x["held_users"] for x in spec["folds"]]
    assert result["objective"] == [0.0250783699, 38, 46]
    compare_design(spec, counts, result)
    tampered = json.loads(DESIGN.read_text(encoding="utf8"))
    tampered["counts_by_mask_user_class"]["common"][0][25] = 0
    with pytest.raises(ValueError, match="support"):
        compare_design(tampered, counts, result)


def test_locked_config_pins_current_design(tmp_path):
    from src.experiments.p54_protocol import load_design, CONFIG

    cfg, spec = load_design()
    assert cfg["name"] == spec["protocol"]
    for key in ("seeds", "candidates", "public_records", "primary"):
        config = json.loads(CONFIG.read_text())
        config[key] = {}
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match="configuration"):
            load_design(path)


def test_counts_keep_owner_and_label_join_by_id():
    from src.experiments.p54_protocol import count_support, MASKS

    rows = [dict(sample_id="x", user_id="user2"), dict(sample_id="y", user_id="user1")]
    masks = {k: np.array([True, k != "RF"]) for k in MASKS}
    labels = {"y": 25, "x": 4}
    counts = count_support(rows, labels, masks, ["user1", "user2"])
    assert counts["ir"][0][25] == counts["ir"][1][4] == 1
    assert counts["RF"][0][25] == 0
    for bad in ({"x": 4}, {"x": 4, "y": -1}, {**labels, "other": 1}):
        with pytest.raises(ValueError):
            count_support(rows, bad, masks, ["user1", "user2"])


def test_forbidden_opens_are_measured_and_blocked():
    from src.experiments.p54_protocol import ReadGuard

    guard = ReadGuard()
    for part in (
        "final4/public.csv",
        "development2_labels.csv",
        "refit14_labels.csv",
        "metadata/manifest.csv",
        "private/id_mapping.csv",
        "final4_labels.csv",
    ):
        with pytest.raises(PermissionError):
            guard("open", (part, "r", 0))
    guard("open", ("train12_labels.csv", "r", 0))
    assert guard.blocked == 6
    assert guard.training_reads == 1
