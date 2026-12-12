"""Synthetic, local-only P54 public record and path fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def test_unlisted_root_fails_before_any_payload_is_opened():
    from src.experiments.p54_assets import Assets

    with pytest.raises(ValueError, match="allowlist"):
        Assets({"public_records": {"unexpected": {"file": "unknown.json"}}})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def archive(tmp_path, monkeypatch):
    from src.experiments import p54_assets as assets

    old = tmp_path / "old"
    run = old / "outputs/run"
    monkeypatch.setattr(assets, "OLD", old)
    monkeypatch.setattr(assets, "RUN", run)
    monkeypatch.setattr(assets, "_HISTORICAL", tmp_path)
    cfg = {"source_protocol": "f" * 64, "public_records": {}}
    train = [{"sample_id": "1" * 64, "user_id": "user1"}]
    val = [{"sample_id": "2" * 64, "user_id": "user6"}]
    pops = {"train12": train, "development2": val, "refit14": train + val}
    refs = {}
    ids = [r["sample_id"] for r in train + val]

    def write(name, data):
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    def add(
        alias, files, *parents, stage=None, kind="raw_cache", pop="refit14", config=None, root=True
    ):
        entries = {write(name, data): sha(data) for name, data in files.items()}
        rows = (
            None
            if pop is None
            else {
                "sample_ids": [r["sample_id"] for r in pops[pop]],
                "user_ids": [r["user_id"] for r in pops[pop]],
                "class_ids": list(range(40)),
            }
        )
        body = {
            "stage": stage or alias,
            "kind": kind,
            "phase": "public" if kind in ("public_weights", "descriptor") else "raw",
            "protocol_sha256": cfg["source_protocol"],
            "complete": True,
            "fixture": False,
            "config": config or {},
            "config_sha256": sha(encoded(config or {})),
            "verification_policy": "direct-metadata-v2",
            "files": entries,
            "rows": rows,
            "row_set_sha256": sha(encoded(rows)),
            "source_hashes": {},
            "raw_input_hashes": {},
            "parents": [refs[p] for p in parents],
            "fit_users": [],
            "select_users": [],
            "adaptation_users": [],
            "predict_users": [] if not rows else rows["user_ids"],
        }
        data = encoded(body)
        filename = sha(alias.encode()) + ".json"
        refs[alias] = {"record_path": write("artifacts/" + filename, data), "sha256": sha(data)}
        if root:
            cfg["public_records"][alias] = {"file": filename, "sha256": sha(data)}

    for pop in pops:
        csv = "sample_id,user_id\n" + "".join(
            f"{r['sample_id']},{r['user_id']}\n" for r in pops[pop]
        )
        add(
            "manifest_" + pop,
            {"protocol/" + pop + ".csv": csv.encode()},
            kind="public_manifest",
            pop=pop,
            root=False,
        )
    for alias in ("source_ops", "source_ops_imu"):
        add(
            alias,
            {"protocol/source_ops_manifest_task1_final.json": b"{}"},
            stage="source_ops",
            kind="descriptor",
            pop=None,
            config={"source_contract_version": 3},
            root=False,
        )
    receipt = {"schema_version": 1, "fixture": False, "weights": {}}
    for name, files, alias in [
        ("mc3", ["mc3_18-a90a0ba3.pth"], None),
        ("yolo", ["yolo11n-pose.pt"], "pose_initializer"),
        (
            "videomae",
            [
                "videomae/config.json",
                "videomae/model.safetensors",
                "videomae/preprocessor_config.json",
            ],
            "visual_initializer",
        ),
    ]:
        payload = {"weights/" + f: b"{}" for f in files}
        receipt["weights"][name] = {
            "validation": {"status": "verified"},
            "files": [
                {"path": write(f, b), "sha256": sha(b), "bytes": len(b)} for f, b in payload.items()
            ],
        }
        if alias:
            add(
                alias,
                {"imports/" + f: b for f, b in payload.items()},
                kind="public_weights",
                pop=None,
                config={"role": name},
                root=False,
            )
    write("protocol/weights_manifest.json", encoded(receipt))
    cfg["weight_receipt_sha256"] = sha(encoded(receipt))
    for alias, parents in [("p28", ["manifest_refit14", "pose_initializer"]), ("p29", ["p28"])]:
        add(
            alias,
            {
                f"imports/pose_roi/refit14/full/{alias}/{d}/{sid}.{s}": b"ok"
                for sid in ids
                for d, s in [("trial_cache", "npz"), ("trial_summary", "json")]
            },
            *parents,
            root=alias == "p29",
        )
    for pop in ("train12", "development2"):
        add(
            "recording_metadata_" + pop,
            {f"protocol/recording_metadata/{pop}.csv": b"time"},
            "manifest_" + pop,
            "p28",
            stage="recording_metadata",
            kind="descriptor",
            pop=None,
            config={"source_contract_version": 3, "partition": pop},
        )
    for alias, prefix in [("visual_features", "imports/"), ("fullwindow_features", "")]:
        add(
            alias,
            {f"{prefix}{alias}/refit14/full/features.npz": b"ok"},
            "p29",
            "visual_initializer",
            "manifest_refit14",
            config={"backbone_frozen": True},
        )
    add("pixels", {"imports/pixels/refit14/full/images.npy": b"pixels"}, "p29", "manifest_refit14")
    add(
        "motion_source",
        {"motion/refit14/full/source/summary.json": b"{}"},
        "p28",
        "manifest_refit14",
        "source_ops",
    )
    add(
        "motion_windows",
        {"motion/refit14/full/windows/summary.json": b"{}"},
        "motion_source",
        "pixels",
        "manifest_refit14",
    )
    add(
        "imu_statistics32",
        {"imu_statistics32/refit14/statistics.npz": b"ok"},
        "manifest_refit14",
        "source_ops_imu",
    )
    add(
        "reconstruction_recipe",
        {"protocol/task11_reconstruction_v2/recipe.json": b"{}"},
        pop=None,
        root=False,
    )
    for name, d in [
        ("skeleton", "p12_skeleton_cache"),
        ("depth", "p12_depth_input"),
        ("thermal", "p12_thermal_input"),
    ]:
        add(
            f"p12_{name}_input",
            {f"task11_reconstruction_v2/{d}/refit14/index.json": b"[]"},
            "reconstruction_recipe",
            "manifest_refit14",
        )
    init = {"enum": "ResNet18_Weights.IMAGENET1K_V1", "sha256": sha(b"ok")}
    add(
        "reconstructed_imagenet_initializer",
        {
            "task11_reconstruction_v2/p12_thermal_initializer/receipt.json": encoded(
                {**init, "recipe": refs["reconstruction_recipe"]}
            ),
            "task11_reconstruction_v2/p12_thermal_initializer/resnet18-f37072fd.pth": b"ok",
        },
        "reconstruction_recipe",
        pop=None,
        config=init,
    )
    transform = {
        "schema_version": 3,
        "scope": "task6_motion",
        "cross_sample_fit": False,
        "imu_instance_normalization": False,
        "external_transform": "identity",
        "operators": ["P31_physical_preprocessing", "P46_body_rotation", "P86_exact_pixel_grid"],
        "motion_record": refs["motion_windows"],
    }
    add(
        "source_transform",
        {f"protocol/motion_transform_{refs['motion_windows']['sha256']}.json": encoded(transform)},
        "source_ops",
        kind="descriptor",
        pop=None,
        config={"source_contract_version": 3, "external_transform": "identity"},
    )
    cfg["development_manifest_sha256"] = sha((run / "protocol/development2.csv").read_bytes())
    # Each synthetic DAG is the trusted root for its own payload/lineage failure test.
    monkeypatch.setattr(assets, "CONFIG_SHA", assets.canonical_hash(cfg))
    return cfg, pops, refs, run


def test_verified_dag_returns_only_scoped_files_and_a_path_free_inventory(archive):
    from src.experiments.p54_assets import Assets

    cfg, pops, _, run = archive
    assets = Assets(cfg)
    assets.verify_rows(pops)
    assert assets.file("manifest_refit14", "refit14.csv") == run / "protocol/refit14.csv"
    assert assets.file("p28", "1" * 64 + ".npz").read_bytes() == b"ok"
    inventory = assets.inventory()
    report = json.dumps(inventory)
    assert len(inventory["records"]) == 23
    assert (
        "1" * 64 not in report and str(run.anchor)[:2] not in report and "trial_cache" not in report
    )
    assert inventory["records"]["p29"]["ancestor_supervised_users"] == []
    assert inventory["records"]["p29"]["holder_users"] == ["user1", "user6"]
    assert inventory["records"]["p29"]["parents"][0]["alias"] == "p28"
    trusted = assets.training_assets()
    assert trusted["recording_metadata_development2"]["holder_users"] == ["user6"]
    assert trusted["manifest_development2"]["holder_users"] == ["user6"]
    assert trusted["pixels"]["holder_users"] == ["user1", "user6"]
    assert trusted["mc3_initializer"]["usage"] == "initializer"
    assert trusted["mc3_initializer"]["holder_users"] == []
    assert "source_ops" not in trusted
    assert "reconstruction_recipe" not in trusted


def replace_root(cfg, refs, alias, **updates):
    from src.experiments import p54_assets

    path = Path(refs[alias]["record_path"])
    data = encoded({**json.loads(path.read_bytes()), **updates})
    path.write_bytes(data)
    cfg["public_records"][alias]["sha256"] = sha(data)
    p54_assets.CONFIG_SHA = p54_assets.canonical_hash(cfg)


def test_modified_root_is_not_trusted(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, _, _ = archive
    cfg["public_records"]["p29"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="allowlist"):
        Assets(cfg)


def test_eager_indices_lazy_trial_and_deduplicated_validation(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, _, run = archive
    trial = run / "imports/pose_roi/refit14/full/p28/trial_cache" / ("1" * 64 + ".npz")
    trial.write_bytes(b"modified")
    assets = Assets(cfg)
    with pytest.raises(ValueError):
        assets.file("p28", trial.name)
    p = assets.file("pixels", "images.npy")
    assert p == assets.file("pixels", "images.npy")
    p.write_bytes(b"modified")
    with pytest.raises(ValueError):
        assets.file("pixels", "images.npy")
    with pytest.raises(ValueError):
        Assets(cfg)


def test_unstamped_large_file_must_match_digest_even_if_the_index_looks_valid(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, _, run = archive
    path = run / "fullwindow_features/refit14/full/features.npz"
    with path.open("ab") as handle:
        handle.truncate(17 * 1024**2)
    with pytest.raises(ValueError, match="digest mismatch"):
        Assets(cfg)


def test_large_mapped_array_is_verified_by_stamp(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, refs, run = archive
    p = run / "imports/visual_features/refit14/full/features.npz"
    with p.open("ab") as f:
        f.truncate(17 * 1024**2)
    stamp = {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns, "sha256": sha(b"ok")}
    config = {"backbone_frozen": True, "import_provenance": {"files": {str(p): stamp}}}
    replace_root(cfg, refs, "visual_features", config=config, config_sha256=sha(encoded(config)))
    assets = Assets(cfg)
    assets.verify_rows(archive[1])
    assert assets.file("visual_features", p.name) == p
    assert (
        assets.inventory()["records"]["visual_features"]["verification"][
            "inherited_digest_and_stamp"
        ]
        == 1
    )
    p.write_bytes(b"ok")
    with pytest.raises(ValueError):
        Assets(cfg)


def test_old_supervision_and_unbound_parent_are_not_public(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, refs, _ = archive
    original = json.loads(Path(refs["p12_skeleton_input"]["record_path"]).read_bytes())
    for delta in [
        {"kind": "predictions"},
        {"stage": "motion_source"},
        {"phase": "select"},
        {"complete": False},
        {"protocol_sha256": "a" * 64},
        {"parents": []},
        {"fit_users": ["user1"]},
        {"normalization_users": ["user6"]},
    ]:
        replace_root(cfg, refs, "p12_skeleton_input", **{**original, **delta})
        with pytest.raises(ValueError):
            Assets(cfg)


def test_public_populations_and_basename_restrictions(archive):
    from src.experiments.p54_assets import Assets

    cfg, pops, _, _ = archive
    assets = Assets(cfg)
    for name in ("../images.npy", "sub/images.npy", "D:/elsewhere/images.npy", "other.npy"):
        with pytest.raises(ValueError):
            assets.file("pixels", name)
    pops["refit14"].reverse()
    with pytest.raises(ValueError, match="ownership"):
        assets.verify_rows(pops)
    pops["refit14"].reverse()
    pops["train12"][0]["user_id"] = "user6"
    with pytest.raises(ValueError):
        assets.verify_rows(pops)


def test_rejects_payload_at_other_role_address_even_with_matching_digest(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, refs, run = archive
    fake = run / "protocol/index.json"
    fake.write_bytes(b"[]")
    replace_root(cfg, refs, "p12_depth_input", files={str(fake): sha(b"[]")})
    with pytest.raises(ValueError, match="payload"):
        Assets(cfg)


def test_transform_must_be_identity_bound_to_exact_windows_record(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, refs, run = archive
    path = run / f"protocol/motion_transform_{refs['motion_windows']['sha256']}.json"
    original = json.loads(path.read_bytes())
    for delta in [
        {"motion_record": refs["motion_source"]},
        {"external_transform": "scale"},
        {"cross_sample_fit": True},
        {"imu_instance_normalization": True},
        {"operators": ["other"]},
    ]:
        payload = encoded({**original, **delta})
        path.write_bytes(payload)
        replace_root(cfg, refs, "source_transform", files={str(path): sha(payload)})
        with pytest.raises(ValueError, match="transform"):
            Assets(cfg)


def test_public_weights_require_authenticated_receipt_and_import_match(archive):
    from src.experiments.p54_assets import Assets

    cfg, _, _, run = archive
    path = run / "protocol/weights_manifest.json"
    body = json.loads(path.read_bytes())
    body["weights"]["yolo"]["files"][0]["sha256"] = "7" * 64
    path.write_bytes(encoded(body))
    with pytest.raises(ValueError):
        Assets(cfg)
    cfg["weight_receipt_sha256"] = sha(encoded(body))
    with pytest.raises(ValueError):
        Assets(cfg)
