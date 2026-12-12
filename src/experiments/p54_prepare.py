"""Run only P54 T1/T2: python -B -m src.experiments.p54_prepare"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from .no_vote_types import canonical_bytes, canonical_hash
from .p54_assets import Assets
from .p54_cache import Dispatcher, TABLES, ARCHIVES, TRIAL_FIELDS, _archive_path, _csv, frame_path
from .p54_lineage import rules
from .p54_protocol import (
    OLD,
    OUTPUT,
    ROOT,
    CONFIG_SHA,
    ReadGuard,
    load_design,
    verified_inputs,
    coverage,
)
from .p54_support import fit_support, teacher_mask, calibration_mask


def disk_budget(free_gib, reserve):
    lower = 7.7
    # Seven RF snapshots. Reserve one full train12 sequence + anchors per fit set
    # (fit population plus exported targets) and one extra set for serial atomic writes.
    components = dict(
        checkpoints=lower,
        rf=round(7 * 31 / 1024, 3),
        sequences_and_anchors=round(7 * 193 / 1024, 3),
        temporary_writes=1.1,
        targets_logs_and_events=1.0,
        new_frame_cache=0,
    )
    peak = round(sum(components.values()), 2)
    return dict(
        free_gib=round(free_gib, 2),
        reserve_gib=reserve,
        training_minimum_gib=lower,
        minimum_shortfall_gib=round(max(0.0, reserve + lower - free_gib), 2),
        fits_lower_bound=free_gib >= reserve + lower,
        peak_components_gib=components,
        estimated_peak_gib=peak,
        peak_shortfall_gib=round(max(0.0, reserve + peak - free_gib), 2),
        fits_estimated_peak=free_gib >= reserve + peak,
        policy="serial atomic writes, no new frame cache, remeasure before T4",
    )


def same(source, result):
    if (
        source.shape != result.shape
        or source.dtype != result.dtype
        or not np.array_equal(source, result, equal_nan=True)
    ):
        raise ValueError("cache batch mismatch")


def publish(root, outputs):
    """Atomically publish one complete preparation. Replay checks bytes, never overwrites."""
    root = Path(root)
    if (
        root.resolve() != root
        or not outputs
        or any(
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or Path(name).drive
            or Path(name).suffix != ".json"
            for name in outputs
        )
    ):
        raise ValueError("unsafe P54 output")
    contents = {name: canonical_bytes(data) for name, data in outputs.items()}
    if root.exists():
        for name, data in contents.items():
            target = root / name
            if target.resolve() != target or not target.is_file() or target.read_bytes() != data:
                raise ValueError("incomplete or mismatched P54 run")
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".p54-") as tmp:
        stage = Path(tmp) / "run"
        for name, data in contents.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        stage.rename(root)


def _sample_ids(rows, masks, labels):
    y = np.array([labels[r["sample_id"]] for r in rows])
    conditions = {
        "class25": y == 25,
        "no_input": ~masks["ir"],
        "unknown_time": masks["ir"] & ~masks["time"],
        "no_imu": masks["ir"] & ~masks["RF"],
        "common_thermal": masks["thermal_overlap"],
        "no_shared_frames": masks["ir"] & ~masks["skeleton_cache"],
    }
    # Also include the first training example from each subject, in reverse request order.
    users = dict.fromkeys(r["user_id"] for r in rows)
    chosen = [int(np.flatnonzero(bit)[0]) for bit in conditions.values()]
    chosen.extend(next(i for i, r in enumerate(rows) if r["user_id"] == u) for u in users)
    return [rows[i]["sample_id"] for i in reversed(list(dict.fromkeys(chosen)))], list(conditions)


def _frames(dispatcher, assets, ids, role):
    index = json.loads(assets.file(role, "index.json").read_bytes())
    thermal = role == "p12_thermal_input"
    folders = (
        _csv(assets.file(role, "thermal_public.csv"))
        if thermal
        else _csv(assets.file("manifest_refit14", "refit14.csv"))
    )
    seen = 0
    for sid in ids:
        result = dispatcher.frame("ABC", role, sid, 0)
        pos = index["sample_ids"].index(sid)
        if not index["valid"][pos]:
            if result is not None:
                raise ValueError("invalid trial must have no frames")
            continue
        row = folders[pos]
        if sid != row["sample_id"]:
            raise ValueError("frame owner mismatch")
        folder = Path(row["thermal_path" if thermal else "depth_path"])
        parent = (
            OLD.parent
            / "datasets/Small-Model-Track/train"
            / ("Thermal" if thermal else "Depth_Color")
        )
        if not folder.resolve(strict=True).is_relative_to(parent.resolve(strict=True)):
            raise ValueError("wrong frame root")
        path = (
            min(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            if thermal
            else index["descriptors"][sid]["depth_frames"][0]
        )
        with Image.open(frame_path(parent, folder, path)) as im:
            same(np.asarray(im.convert("RGB")), result)
        seen += 1
    if not seen:
        raise ValueError("no decoded source frames")
    return {"first_rgb_frames": seen, "missing": len(ids) - seen}


def compare_batches(dispatcher, assets, ids):
    """Independently reselect from source ID tables, including a non-monotonic ordering."""
    checked = {}
    for role, keys in TABLES.items():
        source_ids = [row["sample_id"] for row in _csv(assets.file(role, "rows.csv"))]
        ix = [source_ids.index(sid) for sid in ids]
        batch = dispatcher.batch("ABC", role, ids)
        for k in keys:
            original = np.load(assets.file(role, k + ".npy"), allow_pickle=False, mmap_mode="r")
            same(original[ix], batch[k])
        checked[role] = dict(arrays=len(keys), rows=len(ids))
    for role, keys in ARCHIVES.items():
        batch = dispatcher.batch("ABC", role, ids)
        with np.load(_archive_path(assets, role), allow_pickle=False) as z:
            original_ids = z["sample_ids"].tolist()
            ix = [original_ids.index(sid) for sid in ids]
            for k in keys:
                same(z[k][ix], batch[k])
        checked[role] = dict(arrays=len(keys), rows=len(ids))
    for role, keys in TRIAL_FIELDS.items():
        samples = dispatcher.batch("ABC", role, ids)
        for sid, result in zip(ids, samples, strict=True):
            with np.load(assets.file(role, sid + ".npz"), allow_pickle=False) as z:
                for k in keys:
                    same(z[k], result[k])
        checked[role] = dict(arrays=len(keys), rows=len(ids))
    for role in ("p12_depth_input", "p12_thermal_input"):
        checked[role] = _frames(dispatcher, assets, ids, role)
    return dict(
        rows=len(ids),
        order_sha256=canonical_hash(ids),
        checked=checked,
        comparison="equal dtype, shape and values including matching NaNs",
        mismatches=0,
    )


def check_folds(dispatcher, spec, masks, labels):
    rows = dispatcher.access.fit_rows("ABC")
    positions = {r["sample_id"]: i for i, r in enumerate(rows)}
    seen = set()
    summary = {}
    for fold in spec["folds"]:
        block = fold["id"]
        source = "ABC".replace(block, "")
        fit = dispatcher.access.fit_rows(source)
        held = dispatcher.access.predict_rows(source, block)
        fit_ix = [positions[r["sample_id"]] for r in fit]
        ix = [positions[r["sample_id"]] for r in held]
        if seen.intersection(ix) or set(fit_ix) & set(ix) or len(fit) + len(held) != len(rows):
            raise ValueError("fold overlap or incomplete fit")
        seen.update(ix)
        fit_y = dispatcher.fit_labels(source, labels)
        support = fit_support(fit_y, masks["ir"][fit_ix])
        y = np.array([labels[r["sample_id"]] for r in held])
        kd = teacher_mask(y, support.fit_present, masks["ir"][ix])
        gate = calibration_mask(y, support.fit_present, masks["time"][ix])
        if (
            kd.sum() != fold["held_supported_ir_rows"]
            or gate.sum() != fold["held_gate_calibration_ceiling"]
            or kd[y == 25].any()
            or gate[y == 25].any()
        ):
            raise ValueError("unsupported training or calibration target")
        # A real batch per eight-person pool. No target rows are forwarded.
        sample = [fit[0]["sample_id"], fit[-1]["sample_id"]]
        same(
            dispatcher.batch(source, "pixels", sample)["view_valid"],
            dispatcher.batch("ABC", "pixels", sample)["view_valid"],
        )
        summary[block] = dict(
            fit=len(fit),
            held=len(held),
            valid_ir=int(masks["ir"][ix].sum()),
            supported=int(kd.sum()),
            gate_ceiling=int(gate.sum()),
            missing=np.flatnonzero(~support.fit_present).tolist(),
        )
    if len(seen) != len(rows):
        raise ValueError("incomplete training coverage")
    return summary


def prepare(guard):
    config, spec = load_design()
    assets = Assets(config)
    dispatcher = Dispatcher(assets, spec)
    rows = dispatcher.access.fit_rows("ABC")
    masks = dispatcher.masks()
    labels = verified_inputs(spec)
    stats = coverage(rows, labels, masks, spec)
    folds = check_folds(dispatcher, spec, masks, labels)
    ids, cases = _sample_ids(rows, masks, labels)
    comparison = compare_batches(dispatcher, assets, ids)
    comparison["cases"] = cases
    inventory = assets.inventory()
    inventory["legacy_models"] = {
        "allowed": [],
        "RF": "retrain",
        "P12_select": "retrain",
        "reason": "No OOF reuse. Even for ABC to V, legacy prior present and parity not established.",
    }
    inventory["mapped_pixels_bytes"] = assets.file("pixels", "images.npy").stat().st_size
    if guard.blocked or guard.training_reads != 1:
        raise ValueError("unexpected training or forbidden reads")
    split = dict(
        protocol=config["name"],
        train12=[dict(r) for r in rows],
        validation={
            "users": spec["validation_users"],
            "rows": spec["validation_population"],
            "manifest_sha256": config["development_manifest_sha256"],
        },
        folds=spec["folds"],
        class_ids=spec["class_ids"],
        training_users=spec["training_users"],
    )
    parents = {k: v["sha256"] for k, v in inventory["records"].items()}
    policy = rules(spec["folds"])
    # Adding downstream stages must not change the identity of an already prepared run.
    modules = (
        "p54_protocol",
        "p54_lineage",
        "p54_assets",
        "p54_cache",
        "p54_support",
        "p54_prepare",
        "no_vote_types",
        "imu_rf_teacher",
    )
    code = {
        name: hashlib.sha256(
            (ROOT / "src/experiments" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for name in modules
    }
    identity = dict(
        config_sha256=CONFIG_SHA,
        configuration=config,
        training_inputs=spec["input_sha256"],
        code_sha256=code,
        public_records=parents,
    )
    digest = canonical_hash(identity)
    outputs = {}
    scope = {
        field: []
        for field in (*policy["supervision_fields"], "predict_users", "ancestor_supervised_users")
    }

    def add(name, data, dependencies=(), *, stratified=False):
        links = {key: canonical_hash(outputs[key]) for key in dependencies}
        outputs[name] = {
            **data,
            "protocol_sha256": digest,
            "provenance": {
                **scope,
                "training_support_users": spec["training_users"] if stratified else [],
                "parents": links,
                "source_identity_sha256": digest,
            },
        }

    add("protocol/identity.json", identity)
    base = ("protocol/identity.json",)
    add("protocol/split.json", split, base, stratified=True)
    add("protocol/support.json", stats, ("protocol/split.json",), stratified=True)
    add("protocol/lineage_rules.json", policy, ("protocol/split.json",), stratified=True)
    add("cache_inventory.json", inventory, base)
    add(
        "batch_diff.json",
        comparison,
        ("cache_inventory.json", "protocol/support.json"),
        stratified=True,
    )
    report = dict(
        state="prepared",
        protocol_sha256=digest,
        training_rows=len(rows),
        validation_rows=388,
        folds=folds,
        public_record_count=len(parents),
        forbidden_open_attempts=guard.blocked,
        train_label_opens=guard.training_reads,
        batch_rows=len(ids),
        batch_mismatches=comparison["mismatches"],
        search=stats["search"],
        sha256={name: canonical_hash(doc) for name, doc in outputs.items()},
    )
    outputs["prepared.json"] = report
    return outputs


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This entry point only prepares the fixed P54 T1/T2 run.")
    guard = ReadGuard()
    sys.addaudithook(guard)
    started = time.perf_counter()
    documents = prepare(guard)
    cfg = documents["protocol/identity.json"]["configuration"]
    budget = disk_budget(shutil.disk_usage(ROOT).free / 1024**3, cfg["min_free_gib"])
    publish(OUTPUT, documents)
    print(
        json.dumps(
            dict(
                **documents["prepared.json"],
                disk=budget,
                python=platform.python_version(),
                numpy=np.__version__,
                seconds=round(time.perf_counter() - started, 3),
            )
        )
    )


if __name__ == "__main__":
    main()
