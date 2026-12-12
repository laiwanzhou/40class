"""Batch checks must work without private data or a legacy run."""

import numpy as np
import pytest


def test_join_detects_reassigned_users_and_duplicate_ids():
    from src.experiments.p54_cache import offsets

    rows = [dict(sample_id="b", user_id="u"), dict(sample_id="a", user_id="v")]
    assert offsets(rows, rows[::-1]) == [1, 0]
    for bad in ([rows[0]] * 2, [dict(rows[0], user_id="v")], [dict(rows[1], sample_id="x")]):
        with pytest.raises(ValueError):
            offsets(rows, bad)


def test_batch_cannot_expose_physical_neighbors_or_take_out_of_scope_rows(tmp_path):
    from src.experiments.p54_cache import Slice

    path = tmp_path / "arrays.npy"
    np.save(path, np.arange(6))
    rows = [dict(sample_id="opaque1", user_id="user1"), dict(sample_id="opaque2", user_id="user8")]
    part = Slice(rows, [5, 0], {"features": np.load(path, mmap_mode="r")})
    x = part.take(["opaque2", "opaque1"])["features"]
    assert x.tolist() == [0, 5]
    assert x.base is None and not x.flags.writeable
    for invalid in (["not_mine"], ["opaque1", "opaque1"], [], [-1]):
        with pytest.raises(ValueError):
            part.take(invalid)
    for name in ("raw_path", "class_id", "target_supported", "trial_id"):
        with pytest.raises(ValueError):
            Slice(rows, [5, 0], {name: np.arange(6)})
    with pytest.raises(ValueError):
        Slice(rows, [5, 0], {"features": np.array(["Watch_TV"] * 6)})


def test_masks_cannot_be_joined_by_total_only():
    from src.experiments.p54_cache import derive_masks

    v = np.array([True, False])
    flags = {
        k: v
        for k in (
            "ir",
            "six",
            "full",
            "pixel",
            "motionS",
            "motionI",
            "RF",
            "skeleton_cache",
            "depth",
            "time",
            "thermal_input",
        )
    }
    assert derive_masks(flags)["thermal_overlap"].tolist() == [True, False]
    for key in flags:
        if key not in ("motionS", "thermal_input"):
            with pytest.raises(ValueError):
                derive_masks({**flags, key: ~v})


def test_index_must_match_id_owner_and_validity():
    from src.experiments.p54_cache import check_index

    rows = [dict(sample_id="a", user_id="user1"), dict(sample_id="b", user_id="user8")]
    data = dict(sample_ids=["a", "b"], user_ids=["user1", "user8"], valid=[True, False])
    check_index(data, rows)
    for key in data:
        with pytest.raises(ValueError):
            check_index({**data, key: ([True, 2] if key == "valid" else data[key][::-1])}, rows)


def test_dispatcher_exposes_only_fit_labels_and_valid_times():
    from src.experiments.p54_cache import Dispatcher
    from src.experiments.p54_protocol import load_design
    from src.experiments.p54_lineage import Access

    _, spec = load_design()
    rows = [
        dict(
            sample_id=f"{i:064x}",
            user_id=user,
            ir_available="1",
            depth_available="1",
            imu_available="1",
            skeleton_available="1",
            ir_path="Action_25",
        )
        for i, user in enumerate(spec["training_users"])
    ]
    d = Dispatcher.__new__(Dispatcher)
    d.access = Access(spec["folds"], rows)
    d._times = {r["sample_id"]: None for r in rows}
    labels = {r["sample_id"]: i for i, r in enumerate(rows)}
    got = d.fit_labels("BC", labels)
    assert set(got) == {2, 3, 4, 6, 8, 9, 10, 11}
    with pytest.raises(ValueError):
        d.fit_labels("BC", labels, users=["user1"])
    assert all(
        set(r)
        == {
            "sample_id",
            "user_id",
            "ir_available",
            "depth_available",
            "imu_available",
            "skeleton_available",
            "recording_time",
        }
        for r in d.public_rows("BC")
    )
    with pytest.raises(ValueError):
        d.public_rows("ABC", target="V")
    with pytest.raises(ValueError):
        d.public_rows("BC", target="A")
    with pytest.raises(ValueError):
        d.batch("BC", "pixels", [rows[0]["sample_id"]])
    with pytest.raises(ValueError):
        d.batch("BC", "old_predictions", [rows[2]["sample_id"]])


def test_redirected_trial_cannot_change_users_under_one_root(tmp_path, monkeypatch):
    from src.experiments.p54_cache import frame_path
    from pathlib import Path

    root = tmp_path / "Depth_Color"
    other = root / "user6"
    other.mkdir(parents=True)
    (other / "1.png").touch()
    approved = root / "user1"
    original = Path.resolve

    def redirect(p, strict=False):
        if p.is_relative_to(approved):
            return original(other / p.relative_to(approved), strict=strict)
        return original(p, strict=strict)

    monkeypatch.setattr(Path, "resolve", redirect)
    with pytest.raises(ValueError):
        frame_path(root, approved, approved / "1.png")


def test_decoder_errors_do_not_reveal_private_folders(monkeypatch):
    from src.experiments.p54_cache import Dispatcher

    d = Dispatcher.__new__(Dispatcher)

    def bad_decode(*args):
        raise FileNotFoundError("watch_tv/user1/session.jpg")

    monkeypatch.setattr(d, "_frame", bad_decode)
    with pytest.raises(ValueError, match="unavailable or unauthorized") as error:
        d.frame("ABC", "p12_thermal_input", "unused", 0)
    assert "watch_tv" not in str(error.value)
    assert error.value.__suppress_context__


def test_trial_and_frame_paths_are_bound_to_their_row(tmp_path):
    from src.experiments.p54_cache import frame_path, trial

    root = tmp_path / "Depth_Color"
    folder = root / "person" / "session"
    folder.mkdir(parents=True)
    good = folder / "1.png"
    good.touch()
    assert frame_path(root, folder, good) == good
    for p in (folder.parent / "another.png", tmp_path / "unscoped.png", folder / ".labels"):
        p.touch()
        with pytest.raises(ValueError):
            frame_path(root, folder, p)
    dest = tmp_path / "a.npz"
    np.savez(dest, sample_id="b", valid=True, skeleton=np.ones(1))
    with pytest.raises(ValueError):
        trial(dest, "a", "p12_skeleton_input")
    np.savez(dest, sample_id="a", valid=True, skeleton=np.ones(1), class_id=25)
    with pytest.raises(ValueError):
        trial(dest, "a", "p12_skeleton_input")
