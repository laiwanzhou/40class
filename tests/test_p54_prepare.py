import json

import numpy as np
import pytest


def test_publish_is_replayable_but_never_repairs_drift(tmp_path):
    from src.experiments.p54_prepare import publish

    root = tmp_path / "p54"
    outputs = {"protocol/split.json": {"rows": 12}, "cache_inventory.json": {"valid": True}}
    publish(root, outputs)
    target = root / "protocol/split.json"
    stamp = target.stat().st_mtime_ns
    publish(root, outputs)
    assert stamp == target.stat().st_mtime_ns
    assert json.loads(target.read_bytes()) == outputs["protocol/split.json"]
    target.write_text("corrupt")
    with pytest.raises(ValueError):
        publish(root, outputs)
    assert target.read_text() == "corrupt"


def test_reject_wrong_status_and_incomplete_run(tmp_path):
    from src.experiments.p54_prepare import publish

    outputs = {"protocol/split.json": {}}
    with pytest.raises(ValueError):
        publish(tmp_path, outputs)
    with pytest.raises(ValueError):
        publish(tmp_path / "p54", {"../outside.json": {}})
    assert not (tmp_path / "outside.json").exists()


def test_compare_rejects_wrong_values_and_implicit_casts():
    from src.experiments.p54_prepare import same

    x = np.array([1, 2, np.nan], dtype=np.float32)
    same(x, x.copy())
    for bad in (x[::-1], x.astype(float), x.reshape(3, 1)):
        with pytest.raises(ValueError):
            same(x, bad)


def test_disk_reserve_blocks_larger_runs():
    from src.experiments.p54_prepare import disk_budget

    assert disk_budget(20.82, 20)["minimum_shortfall_gib"] == 6.88
    assert not disk_budget(20.82, 20)["fits_lower_bound"]
    assert disk_budget(50, 20)["fits_lower_bound"]
    budget = disk_budget(28, 20)
    assert 10 < budget["estimated_peak_gib"] < 13
    assert not budget["fits_estimated_peak"]
    assert budget["peak_components_gib"]["new_frame_cache"] == 0
    assert budget["peak_shortfall_gib"] > 2
