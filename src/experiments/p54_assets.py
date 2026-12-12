"""Read-only allowlist for the P54 public inputs of the archived v3 run."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from pathlib import Path

from .no_vote_types import canonical_hash
from .p54_protocol import OLD, RUN, CONFIG_SHA

_HISTORICAL = Path("D:/work/2026.7.14_kaggle")
_ROOTS = {
    "p29": ("p28",),
    "visual_features": ("p29", "visual_initializer", "manifest_refit14"),
    "pixels": ("p29", "manifest_refit14"),
    "fullwindow_features": ("p29", "visual_initializer", "manifest_refit14"),
    "motion_source": ("p28", "manifest_refit14", "source_ops"),
    "motion_windows": ("motion_source", "pixels", "manifest_refit14"),
    "imu_statistics32": ("manifest_refit14", "source_ops_imu"),
    "p12_skeleton_input": ("reconstruction_recipe", "manifest_refit14"),
    "p12_depth_input": ("reconstruction_recipe", "manifest_refit14"),
    "p12_thermal_input": ("reconstruction_recipe", "manifest_refit14"),
    "reconstructed_imagenet_initializer": ("reconstruction_recipe",),
    "recording_metadata_train12": ("manifest_train12", "p28"),
    "recording_metadata_development2": ("manifest_development2", "p28"),
    "source_transform": ("source_ops",),
}
_PARENTS = {**_ROOTS, "p28": ("manifest_refit14", "pose_initializer")}
_POPULATIONS = ("train12", "development2", "refit14")
_DESCRIPTORS = {
    "source_ops",
    "source_ops_imu",
    "source_transform",
    "recording_metadata_train12",
    "recording_metadata_development2",
}
_PUBLIC_WEIGHTS = {"pose_initializer", "visual_initializer"}
_NO_ROWS = (
    _DESCRIPTORS | _PUBLIC_WEIGHTS | {"reconstruction_recipe", "reconstructed_imagenet_initializer"}
)


_FIELDS = {
    "adaptation_users",
    "complete",
    "config",
    "config_sha256",
    "files",
    "fit_users",
    "fixture",
    "kind",
    "parents",
    "phase",
    "predict_users",
    "protocol_sha256",
    "raw_input_hashes",
    "row_set_sha256",
    "rows",
    "select_users",
    "source_hashes",
    "stage",
    "verification_policy",
}
# Exact run-relative layouts keep even a valid basename inside its assigned role.
_DIRECT = {
    **{f"manifest_{pop}": {f"protocol/{pop}.csv"} for pop in _POPULATIONS},
    **{
        f"recording_metadata_{pop}": {f"protocol/recording_metadata/{pop}.csv"}
        for pop in _POPULATIONS[:2]
    },
    "pose_initializer": {"imports/weights/yolo11n-pose.pt"},
    "visual_initializer": {
        "imports/weights/videomae/" + n
        for n in ("config.json", "preprocessor_config.json", "model.safetensors")
    },
    "source_ops": {"protocol/source_ops_manifest_task1_final.json"},
    "source_ops_imu": {"protocol/source_ops_manifest_task1_final.json"},
    "visual_features": {"imports/visual_features/refit14/full/features.npz"},
    "fullwindow_features": {"fullwindow_features/refit14/full/features.npz"},
    "motion_source": {"motion/refit14/full/source/summary.json"},
    "imu_statistics32": {"imu_statistics32/refit14/statistics.npz"},
    "pixels": {
        "imports/pixels/refit14/full/" + n
        for n in (
            "completed.npy",
            "images.npy",
            "rows.csv",
            "source_frame_indices.npy",
            "source_time_seconds.npy",
            "view_quality.npy",
            "view_valid.npy",
        )
    },
    "motion_windows": {
        "motion/refit14/full/windows/" + n
        for n in (
            "completed.npy",
            "imu_bin_mask.npy",
            "imu_bin_statistics.npy",
            "imu_global_mask.npy",
            "imu_global_statistics.npy",
            "imu_sequence_mask.npy",
            "imu_sequences.npy",
            "rows.csv",
            "skeleton_feature_mask.npy",
            "skeleton_features.npy",
            "skeleton_frame_quality.npy",
            "skeleton_joint_mask.npy",
            "skeleton_relation_mask.npy",
            "skeleton_relations.npy",
            "source_frame_indices.npy",
            "source_time_seconds.npy",
            "summary.json",
        )
    },
    "reconstruction_recipe": {"protocol/task11_reconstruction_v2/recipe.json"},
    "p12_skeleton_input": {"task11_reconstruction_v2/p12_skeleton_cache/refit14/index.json"},
    "p12_depth_input": {"task11_reconstruction_v2/p12_depth_input/refit14/index.json"},
    "p12_thermal_input": {
        "task11_reconstruction_v2/p12_thermal_input/refit14/" + n
        for n in ("index.json", "thermal_public.csv")
    },
    "reconstructed_imagenet_initializer": {
        "task11_reconstruction_v2/p12_thermal_initializer/" + n
        for n in ("receipt.json", "resnet18-f37072fd.pth")
    },
}
_TRIAL_DIRS = {
    "p28": {
        "npz": "imports/pose_roi/refit14/full/p28/trial_cache",
        "json": "imports/pose_roi/refit14/full/p28/trial_summary",
    },
    "p29": {
        "npz": "imports/pose_roi/refit14/full/p29/trial_cache",
        "json": "imports/pose_roi/refit14/full/p29/trial_summary",
    },
    "visual_features": {
        "npz": "imports/visual_features/refit14/full/trial_cache",
        "json": "imports/visual_features/refit14/full/trial_cache",
    },
    "motion_source": {"npz": "motion/refit14/full/source/trials"},
    "p12_skeleton_input": {"npz": "task11_reconstruction_v2/p12_skeleton_cache/refit14"},
}


def _payload_allowed(alias, path, ids):
    if path.as_posix() in _DIRECT.get(alias, ()):
        return True
    if alias == "source_transform":
        return re.fullmatch(r"protocol/motion_transform_[0-9a-f]{64}\.json", path.as_posix())
    trial = _TRIAL_DIRS.get(alias, {}).get(path.suffix[1:])
    return (
        trial
        and trial == path.parent.as_posix()
        and path.stem in ids
        and re.fullmatch("[0-9a-f]{64}", path.stem)
    )


def _read(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("public record digest mismatch")
    return json.loads(data)


def _role(alias):
    if alias in _DESCRIPTORS:
        stage = (
            "recording_metadata"
            if alias.startswith("recording_metadata_")
            else alias.removesuffix("_imu")
        )
        return stage, "descriptor", "public"
    if alias in _PUBLIC_WEIGHTS:
        return alias, "public_weights", "public"
    return alias, "public_manifest" if alias.startswith("manifest_") else "raw_cache", "raw"


def _check_record(alias, record, protocol):
    if set(record) != _FIELDS:
        raise ValueError(f"unexpected public record schema at {alias}")
    cfg, rows = record["config"], record["rows"]
    if (
        (record["stage"], record["kind"], record["phase"]) != _role(alias)
        or record["complete"] is not True
        or record["fixture"] is not False
        or record["verification_policy"] != "direct-metadata-v2"
        or record["protocol_sha256"] != protocol
        or record["raw_input_hashes"]
        or any(record[k] != [] for k in ("fit_users", "select_users", "adaptation_users"))
    ):
        raise ValueError(f"unapproved public record or learning ancestor at {alias}")
    if (
        canonical_hash(cfg) != record["config_sha256"]
        or canonical_hash(rows) != record["row_set_sha256"]
        or (rows is None) != (alias in _NO_ROWS)
        or (rows is None and record["predict_users"])
    ):
        raise ValueError(f"record identity mismatch at {alias}")
    if alias in _DESCRIPTORS and cfg.get("source_contract_version") != 3:
        raise ValueError("wrong public descriptor version")
    if (
        alias in {"visual_features", "fullwindow_features"}
        and cfg.get("backbone_frozen") is not True
    ):
        raise ValueError("unfrozen historical features")


class Assets:
    """Verify the public DAG rooted in a caller-authenticated P54 configuration."""

    def __init__(self, config):
        if canonical_hash(config) != CONFIG_SHA or set(config["public_records"]) != set(_ROOTS):
            raise ValueError("invalid P54 public record allowlist")
        if not _HISTORICAL.samefile(OLD.parent) or RUN.resolve() != RUN:
            raise ValueError("historical root must identify the same physical project")
        self._logical = _HISTORICAL / RUN.relative_to(OLD.parent)
        self._protocol = config["source_protocol"]
        self._dev_digest = config["development_manifest_sha256"]
        self._refs, self._records, self._files = {}, {}, {}
        self._verified = {}
        self._rows_verified = False
        for alias, ref in config["public_records"].items():
            self._visit(alias, self._logical / "artifacts" / ref["file"], ref["sha256"])
        for alias, files in self._files.items():
            for name in files:
                if not re.fullmatch(r"[a-f0-9]{64}\.(npz|json)", name):
                    self.file(alias, name)
        self._check_transform()
        self._check_weights(config["weight_receipt_sha256"])

    def _ref_matches(self, alias, link):
        return (Path(link["record_path"]), link["sha256"]) == self._refs[alias]

    def _check_transform(self):
        alias = "source_transform"
        name = "motion_transform_" + self._refs["motion_windows"][1] + ".json"
        if set(self._files[alias]) != {name}:
            raise ValueError("unbound motion transform")
        data = json.loads(self.file(alias, name).read_bytes())
        if (
            self._records[alias]["config"].get("external_transform") != "identity"
            or data.get("schema_version") != 3
            or data.get("scope") != "task6_motion"
            or data.get("external_transform") != "identity"
            or data.get("cross_sample_fit") is not False
            or data.get("imu_instance_normalization") is not False
            or data.get("operators")
            != ["P31_physical_preprocessing", "P46_body_rotation", "P86_exact_pixel_grid"]
            or not self._ref_matches("motion_windows", data["motion_record"])
        ):
            raise ValueError("unexpected motion transform identity or source")

    def _check_weights(self, receipt_digest):
        receipt = RUN / "protocol/weights_manifest.json"
        self._verify(receipt, receipt_digest)
        doc = json.loads(receipt.read_bytes())
        expected = {
            "mc3": {"mc3_18-a90a0ba3.pth"},
            "videomae": {
                "videomae/config.json",
                "videomae/preprocessor_config.json",
                "videomae/model.safetensors",
            },
            "yolo": {"yolo11n-pose.pt"},
        }
        if (
            doc["schema_version"] != 1
            or doc["fixture"] is not False
            or set(doc["weights"]) != set(expected)
        ):
            raise ValueError("unexpected public weights receipt")
        weights = {}
        for role, names in expected.items():
            entry = doc["weights"][role]
            addresses = {self._logical / "weights" / n for n in names}
            if (
                entry["validation"]["status"] != "verified"
                or len(entry["files"]) != len(names)
                or {Path(f["path"]) for f in entry["files"]} != addresses
            ):
                raise ValueError("unapproved public weights")
            for item in entry["files"]:
                path = RUN / Path(item["path"]).relative_to(self._logical)
                digest = item["sha256"]
                if role != "mc3":
                    alias = "visual_initializer" if role == "videomae" else "pose_initializer"
                    if (
                        self._files[alias][path.name][1] != digest
                        or self._records[alias]["config"]["role"] != role
                    ):
                        raise ValueError("imported weight differs from receipt")
                # The v3 weights and imported initializer can be two hardlinks.
                stamp = None
                if role != "mc3":
                    imported, _, imported_stamp = self._files[alias][path.name]
                    if path.samefile(imported):
                        stamp = imported_stamp
                self._verify(path, digest, stamp)
                if self._verified[path][1][2] != item["bytes"]:
                    raise ValueError("weight size differs from receipt")
                weights[path.name] = {
                    "role": role,
                    "sha256": digest,
                    "verification": self._verified[path][2],
                }
        alias = "reconstructed_imagenet_initializer"
        init = json.loads(self.file(alias, "receipt.json").read_bytes())
        cfg = self._records[alias]["config"]
        if (
            init["enum"] != "ResNet18_Weights.IMAGENET1K_V1"
            or init["enum"] != cfg["enum"]
            or not self._ref_matches("reconstruction_recipe", init["recipe"])
            or init["sha256"] != cfg["sha256"]
            or init["sha256"] != self._files[alias]["resnet18-f37072fd.pth"][1]
        ):
            raise ValueError("unbound P12 initializer")
        self._weights = {"receipt_sha256": receipt_digest, "files": weights}

    def _visit(self, alias, address, digest):
        path = Path(address)
        if path.parent != self._logical / "artifacts" or not re.fullmatch(
            r"[a-f0-9]{64}\.json", path.name
        ):
            raise ValueError("unapproved record address")
        ref = path, digest
        if alias in self._refs:
            if self._refs[alias] != ref:
                raise ValueError(f"conflicting public reference at {alias}")
            return
        physical = RUN / "artifacts" / path.name
        if physical.resolve(strict=True) != physical:
            raise ValueError("redirected public record")
        record = _read(physical, digest)
        _check_record(alias, record, self._protocol)
        self._refs[alias] = ref
        self._records[alias] = record
        for parent, link in zip(_PARENTS.get(alias, ()), record["parents"], strict=True):
            self._visit(parent, link["record_path"], link["sha256"])
        files = {}
        ids = set(record["rows"]["sample_ids"]) if record["rows"] else set()
        for name, sha in record["files"].items():
            relative = Path(name).relative_to(self._logical)
            if ".." in relative.parts or relative.name in files:
                raise ValueError("ambiguous or unsafe public file")
            if not _payload_allowed(alias, relative, ids) or not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError(f"unapproved public payload at {alias}")
            cfg = record["config"]
            stamp = cfg.get("payload_stamps", {}).get(relative.name)
            if "import_provenance" in cfg:
                imported = cfg["import_provenance"]["files"].get(name)
                if not imported or imported["sha256"] != sha:
                    raise ValueError("historical import digest mismatch")
                stamp = [imported["bytes"], imported["mtime_ns"]]
            files[relative.name] = (RUN / relative, sha, stamp)
        if not files:
            raise ValueError("empty public record")
        self._files[alias] = files

    def verify_rows(self, populations):
        """Compare the ordered opaque sample and user IDs at every ancestor."""
        indexed = {}
        for name in _POPULATIONS:
            rows = populations[name]
            ids = [r["sample_id"] for r in rows]
            if (
                len(set(ids)) != len(ids)
                or not ids
                or any(not re.fullmatch("[0-9a-f]{64}", i) for i in ids)
            ):
                raise ValueError("invalid public IDs")
            indexed[name] = dict(zip(ids, (r["user_id"] for r in rows)))
        train, validation, union = (indexed[k] for k in _POPULATIONS)
        if (
            train.keys() & validation.keys()
            or set(train.values()) & set(validation.values())
            or union != train | validation
        ):
            raise ValueError("invalid public populations")
        for alias, record in self._records.items():
            if alias in _NO_ROWS:
                continue
            pop = alias.removeprefix("manifest_") if alias.startswith("manifest_") else "refit14"
            expected = indexed[pop]
            if record["rows"] != {
                "sample_ids": list(expected),
                "user_ids": list(expected.values()),
                "class_ids": list(range(40)),
            } or sorted(record["predict_users"]) != sorted(set(expected.values())):
                raise ValueError(f"public row ownership mismatch at {alias}")
        if self._files["manifest_development2"]["development2.csv"][1] != self._dev_digest:
            raise ValueError("development population identity mismatch")
        self._rows_verified = True

    def file(self, alias, basename):
        """Return an authenticated physical input path to the restricted reader."""
        if basename not in self._files.get(alias, {}):
            raise ValueError("unregistered public payload")
        path, digest, stamp = self._files[alias][basename]
        self._verify(path, digest, stamp)
        return path

    def _verify(self, path, digest, historical=None):
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("redirected public payload")
        stat = path.stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if historical is not None and historical != list(stamp[2:]):
            raise ValueError("historical public stamp mismatch")
        if path in self._verified:
            if self._verified[path][:2] != (digest, stamp):
                raise ValueError("public payload changed during verification")
            return
        if (
            historical
            and stat.st_size > 16 * 1024**2
            and path.suffix in {".npy", ".npz", ".pth", ".safetensors"}
        ):
            mode = "inherited_digest_and_stamp"
        else:
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError("public payload digest mismatch")
            mode = "sha256"
        self._verified[path] = digest, stamp, mode

    def training_assets(self):
        """Trusted graph roots. Public descriptors alone cannot confer row access."""
        if not self._rows_verified:
            raise ValueError("public populations have not been verified")
        roots = {}
        for alias, record in self._records.items():
            owners = record["predict_users"]
            if alias in _PUBLIC_WEIGHTS or alias == "reconstructed_imagenet_initializer":
                usage = "initializer"
            elif owners:
                usage = "rows"
            elif alias.startswith("recording_metadata_"):
                partition = alias.removeprefix("recording_metadata_")
                if record["config"]["partition"] != partition:
                    raise ValueError("unexpected metadata partition")
                owners = self._records["manifest_" + partition]["predict_users"]
                usage = "rows"
            else:
                continue
            roots[alias] = dict(
                sha256=self._refs[alias][1], holder_users=sorted(owners), usage=usage
            )
        roots["mc3_initializer"] = dict(
            sha256=self._weights["files"]["mc3_18-a90a0ba3.pth"]["sha256"],
            holder_users=[],
            usage="initializer",
        )
        return roots

    def inventory(self):
        records = {}
        for alias, record in self._records.items():
            records[alias] = {
                "stage": record["stage"],
                "kind": record["kind"],
                "phase": record["phase"],
                "sha256": self._refs[alias][1],
                "parents": [
                    {"alias": p, "sha256": self._refs[p][1]} for p in _PARENTS.get(alias, ())
                ],
                "holder_users": sorted(record["predict_users"]),
                "ancestor_supervised_users": [],
                "file_count": len(record["files"]),
                "verification": dict(
                    Counter(
                        self._verified[p][2] if p in self._verified else "trial_sha256_on_access"
                        for p, _, _ in self._files[alias].values()
                    )
                ),
                "row_set_sha256": record["row_set_sha256"],
            }
        return {
            "source_protocol": self._protocol,
            "records": records,
            "rows_verified": self._rows_verified,
            "weights": self._weights,
            "training_assets": self.training_assets(),
            "motion_record_sha256": self._refs["motion_windows"][1],
        }
