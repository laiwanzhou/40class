"""Read-only P54 dispatcher. Never pass this object or its backing tables to workers."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

from .p54_lineage import Access
from .p54_protocol import OLD

PIXELS = (
    "completed",
    "images",
    "source_frame_indices",
    "source_time_seconds",
    "view_quality",
    "view_valid",
)
MOTION = (
    "completed",
    "imu_bin_mask",
    "imu_bin_statistics",
    "imu_global_mask",
    "imu_global_statistics",
    "imu_sequence_mask",
    "imu_sequences",
    "skeleton_feature_mask",
    "skeleton_features",
    "skeleton_frame_quality",
    "skeleton_joint_mask",
    "skeleton_relation_mask",
    "skeleton_relations",
    "source_frame_indices",
    "source_time_seconds",
)
FEATURES = ("features", "kinetics_logits", "valid")
IMU = ("features", "masks", "valid", "device_count", "duration_seconds")
FIELDS = set(PIXELS + MOTION + FEATURES + IMU)
TABLES = {"pixels": PIXELS, "motion_windows": MOTION}
ARCHIVES = {"visual_features": FEATURES, "fullwindow_features": FEATURES, "imu_statistics32": IMU}
INDEXES = ("p12_depth_input", "p12_thermal_input", "p12_skeleton_input")


def offsets(physical, rows):
    index = {row["sample_id"]: (i, row["user_id"]) for i, row in enumerate(physical)}
    if len(index) != len(physical) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate cache ID")
    positions = []
    for row in rows:
        i, owner = index.get(row["sample_id"], (None, None))
        if i is None or owner != row["user_id"]:
            raise ValueError("cache ID/owner mismatch")
        positions.append(i)
    return positions


def check_index(data, physical):
    if (
        list(data["sample_ids"]) != [r["sample_id"] for r in physical]
        or list(data["user_ids"]) != [r["user_id"] for r in physical]
        or np.asarray(data["valid"]).dtype != np.bool_
        or np.shape(data["valid"]) != (len(physical),)
    ):
        raise ValueError("ID, owner or validity mismatch")


def _readonly(a):
    out = np.array(a, copy=True, subok=False)
    if out.dtype.kind not in "biuf":
        raise ValueError("unsafe cache payload")
    out.setflags(write=False)
    return out


def _indices(lookup, ids):
    ids = tuple(ids)
    if (
        not ids
        or any(type(s) is not str or s not in lookup for s in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("out-of-scope, empty or duplicate ID request")
    return [lookup[s] for s in ids]


class Slice:
    """Dispatcher internal. Only the detached output of take may cross a worker boundary."""

    def __init__(self, rows, positions, arrays):
        self._lookup = dict(zip((r["sample_id"] for r in rows), positions, strict=True))
        if (
            not arrays
            or not arrays.keys() <= FIELDS
            or len(self._lookup) != len(rows)
            or any(a.dtype.kind not in "biuf" for a in arrays.values())
        ):
            raise ValueError("invalid field or data type")
        self._arrays = arrays

    def take(self, ids):
        ix = _indices(self._lookup, ids)
        return {key: _readonly(a[ix]) for key, a in self._arrays.items()}


def derive_masks(bits):
    """All arguments in training ID order, before consulting any training labels."""
    if any(b.shape != bits["ir"].shape or b.dtype != np.bool_ for b in bits.values()):
        raise ValueError("invalid mask")
    ir, sk, imu, sd = (bits[k] for k in ("ir", "motionS", "RF", "skeleton_cache"))
    if (
        any(not np.array_equal(ir, bits[k]) for k in ("six", "full", "pixel"))
        or not np.array_equal(ir, bits["pixel"] | sk | imu)
        or not np.array_equal(imu, bits["motionI"])
        or not np.array_equal(sd, bits["depth"])
        or (bits["time"] & ~ir).any()
    ):
        raise ValueError("per-ID input disagreement")
    return dict(
        all=np.ones_like(ir),
        ir=ir,
        motionS=sk,
        RF=imu,
        skeleton_cache=sd,
        thermal_input=bits["thermal_input"],
        time=bits["time"],
        common=sd & imu,
        mix=sd | imu,
        thermal_overlap=bits["thermal_input"] & (sd | imu),
    )


TRIAL_FIELDS = {
    "p28": ("ir_boxes_xyxy_conf", "ir_keypoints_xy_conf", "ir_person_count", "available"),
    "p29": ("roi_boxes_xyxy", "roi_quality", "roi_valid", "roi_source", "available"),
    "p12_skeleton_input": ("skeleton", "valid"),
    "motion_source": (
        "frame_time_seconds",
        "skeleton_features",
        "skeleton_feature_mask",
        "skeleton_joint_mask",
        "skeleton_relations",
        "skeleton_relation_mask",
        "skeleton_frame_quality",
        "skeleton_person_count",
        "skeleton_clip_scale",
        "imu_values",
        "imu_time_seconds",
        "imu_frame_index",
        "imu_device_offsets",
        "imu_interval_counts",
        "imu_device_mask",
        "available",
    ),
}


def trial(path, sid, role):
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["sample_id"].item()) != sid
            or (role != "p12_skeleton_input" and z["completed"].item() is not True)
            or (role == "p12_skeleton_input" and set(z.files) != {"sample_id", "skeleton", "valid"})
        ):
            raise ValueError("invalid trial or owner")
        return {key: _readonly(z[key]) for key in TRIAL_FIELDS[role]}


def _physical(path):
    """Translate only the approved legacy prefix. No redirects beneath that prefix."""
    logical = Path(path)
    historical = Path("D:/work/2026.7.14_kaggle")
    if logical.is_relative_to(historical):
        if not historical.samefile(OLD.parent):
            raise ValueError("invalid historical root")
        logical = OLD.parent / logical.relative_to(historical)
    if (
        not logical.is_absolute()
        or ".." in logical.parts
        or logical.resolve(strict=True) != logical
    ):
        raise ValueError("redirected raw input")
    return logical


def frame_path(root, folder, path):
    frame = _physical(path)
    owner = _physical(folder)
    if (
        not owner.is_relative_to(_physical(root))
        or frame.parent != owner
        or frame.suffix.lower() not in {".jpg", ".jpeg", ".png"}
        or not frame.is_file()
    ):
        raise ValueError("invalid frame ownership")
    return frame


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _time(r):
    if r["timestamp_available"] == "0":
        return None
    seconds = float(r["start_seconds"])
    if r["timestamp_available"] != "1" or not (0 <= seconds < 86400):
        raise ValueError("invalid recording time")
    return date.fromisoformat(r["recording_date"]).isoformat(), seconds


def _tables(assets, physical):
    mapped = {}
    for role, keys in TABLES.items():
        if _csv(assets.file(role, "rows.csv")) != physical:
            raise ValueError("unbound cache ordering")
        arrays = {
            name: np.load(assets.file(role, name + ".npy"), allow_pickle=False, mmap_mode="r")
            for name in keys
        }
        if (
            any(len(a) != len(physical) for a in arrays.values())
            or not (arrays["completed"] == 1).all()
        ):
            raise ValueError("incomplete physical cache")
        mapped[role] = arrays
    return mapped


def _archive_path(assets, role):
    return assets.file(role, "statistics.npz" if role == "imu_statistics32" else "features.npz")


def _validity(assets, role, physical):
    with np.load(_archive_path(assets, role), allow_pickle=False) as z:
        if z["sample_ids"].tolist() != [r["sample_id"] for r in physical] or (
            role != "imu_statistics32" and z["class_ids"].tolist() != list(range(40))
        ):
            raise ValueError("unbound feature order or class axis")
        valid = z["valid"]
        if valid.shape != (len(physical),) or valid.dtype != np.bool_:
            raise ValueError("invalid feature availability")
        return valid


class Dispatcher:
    """Trusted dispatcher only. The frozen-model export path opens in a later phase."""

    def __init__(self, assets, spec):
        self._assets = assets
        populations = {
            k: _csv(assets.file("manifest_" + k, k + ".csv"))
            for k in ("train12", "development2", "refit14")
        }
        assets.verify_rows(populations)
        train, dev, physical = (populations[k] for k in ("train12", "development2", "refit14"))
        self.access = Access(spec["folds"], train, dev)
        if (
            len(train) != 2039
            or [sum(r["user_id"] == u for r in dev) for u in ("user6", "user7")] != [203, 185]
            or sum(r["ir_available"] == "1" for r in dev) != 385
            or len(physical) != 2427
            or any(physical[i] != r for i, r in zip(offsets(physical, train + dev), train + dev))
        ):
            raise ValueError("population mismatch")
        self._times = {}
        for part in ("train12", "development2"):
            times = _csv(assets.file("recording_metadata_" + part, part + ".csv"))
            rows = populations[part]
            if offsets(rows, times) != list(range(len(rows))) or any(
                r["partition"] != part for r in times
            ):
                raise ValueError("recording order mismatch")
            if part == "train12":
                self._times = {r["sample_id"]: _time(r) for r in times}
        self._physical = physical
        self._positions = {r["sample_id"]: i for i, r in enumerate(physical)}
        self._mapped = _tables(assets, physical)
        self._index = {}
        for role in INDEXES:
            index = json.loads(assets.file(role, "index.json").read_bytes())
            check_index(index, physical)
            if role != "p12_skeleton_input":
                if set(index["descriptors"]) != {
                    sid for sid, v in zip(index["sample_ids"], index["valid"]) if v
                }:
                    raise ValueError("invalid frame index")
            self._index[role] = index
        self._thermal = _csv(assets.file("p12_thermal_input", "thermal_public.csv"))
        if offsets(physical, self._thermal) != list(range(len(physical))):
            raise ValueError("invalid thermal ownership")
        self._valid = {role: _validity(assets, role, physical) for role in ARCHIVES}

    def masks(self):
        rows = self.access.fit_rows("ABC")
        ix = offsets(self._physical, rows)

        def any_row(role, key):
            return self._mapped[role][key][ix].reshape(len(ix), -1).any(1)

        def indexed(role):
            return np.asarray(self._index[role]["valid"])[ix]

        motion_i = self._mapped["motion_windows"]["imu_global_mask"][ix, :, 0].any(1) | any_row(
            "motion_windows", "imu_sequence_mask"
        )
        return derive_masks(
            dict(
                ir=np.array([r["ir_available"] == "1" for r in rows]),
                time=np.array([self._times[r["sample_id"]] is not None for r in rows]),
                six=self._valid["visual_features"][ix],
                full=self._valid["fullwindow_features"][ix],
                pixel=any_row("pixels", "view_valid"),
                motionS=any_row("motion_windows", "skeleton_joint_mask"),
                motionI=motion_i,
                RF=self._valid["imu_statistics32"][ix],
                skeleton_cache=indexed("p12_skeleton_input"),
                depth=indexed("p12_depth_input"),
                thermal_input=indexed("p12_thermal_input"),
            )
        )

    def fit_labels(self, source, labels, *, users=None):
        rows = self.access.fit_rows(source, users)
        return _readonly([labels[r["sample_id"]] for r in rows])

    def public_rows(self, source, *, users=None, target=None):
        if target is not None:
            raise ValueError("prediction needs a verified frozen model")
        return tuple(
            {**r, "recording_time": self._times[r["sample_id"]]}
            for r in self.access.fit_rows(source, users)
        )

    def batch(self, source, role, ids, *, users=None):
        rows = self.access.fit_rows(source, users)
        ids = tuple(ids)
        lookup = {r["sample_id"]: i for i, r in enumerate(rows)}
        _indices(lookup, ids)
        if role not in TABLES and role not in ARCHIVES and role not in TRIAL_FIELDS:
            raise ValueError("unknown or learned asset")
        positions = [self._positions[r["sample_id"]] for r in rows]
        if role in TABLES:
            return Slice(rows, positions, self._mapped[role]).take(ids)
        if role in ARCHIVES:
            # ZIP inflates each requested member privately. Never export the full 14-user array.
            with np.load(_archive_path(self._assets, role), allow_pickle=False) as z:
                arrays = {key: z[key] for key in ARCHIVES[role]}
                if any(len(v) != len(self._physical) for v in arrays.values()):
                    raise ValueError("cache lengths disagree")
                return Slice(rows, positions, arrays).take(ids)
        return tuple(trial(self._assets.file(role, sid + ".npz"), sid, role) for sid in ids)

    def frame(self, source, role, sid, number, *, users=None):
        """Raw, unaugmented RGB pixels. No path, filename, EXIF or trial metadata."""
        try:
            return self._frame(source, role, sid, number, users)
        except (OSError, IndexError, ValueError, RuntimeError) as error:
            raise ValueError(
                f"unavailable or unauthorized frame ({type(error).__name__})"
            ) from None

    def _frame(self, source, role, sid, number, users):
        from PIL import Image

        _indices(
            {r["sample_id"]: i for i, r in enumerate(self.access.fit_rows(source, users))}, [sid]
        )
        i = self._positions[sid]
        if (
            role not in ("p12_depth_input", "p12_thermal_input")
            or type(number) != int
            or number < 0
        ):
            raise ValueError("invalid frame request")
        if not self._index[role]["valid"][i]:
            return None
        desc = self._index[role]["descriptors"][sid]
        base = OLD.parent / "datasets/Small-Model-Track/train"
        if role == "p12_depth_input":
            folder = Path(self._physical[i]["depth_path"])
            frame = frame_path(base / "Depth_Color", folder, desc["depth_frames"][number])
        else:
            folder = Path(self._thermal[i]["thermal_path"])
            if folder != Path(desc["thermal_dir"]) or not _physical(folder).is_relative_to(
                _physical(base / "Thermal")
            ):
                raise ValueError("foreign thermal directory")
            paths = sorted(
                p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
            frame = frame_path(base / "Thermal", folder, paths[number])
        with Image.open(frame) as image:
            return _readonly(image.convert("RGB"))
