from collections import Counter

import pytest

from echo.datasets.mimii import (
    Recording,
    discover,
    read_manifest,
    resolve,
    select,
    split,
    write_manifest,
)


@pytest.fixture
def mimii_root(tmp_path):
    root = tmp_path / "mimii"
    for machine_id, n_normal, n_abnormal in [("id_00", 20, 4), ("id_02", 10, 8)]:
        for label, n in [("normal", n_normal), ("abnormal", n_abnormal)]:
            folder = root / "6_dB_fan" / "fan" / machine_id / label
            folder.mkdir(parents=True)
            for i in range(n):
                (folder / f"{i:08d}.wav").touch()
    (root / "README.txt").touch()
    (root / "6_dB_fan" / "fan" / "id_00" / "other").mkdir()
    (root / "6_dB_fan" / "fan" / "id_00" / "other" / "x.wav").touch()
    return root


def test_discover_parses_layout(mimii_root):
    recs = discover(mimii_root)
    assert len(recs) == 42
    first = recs[0]
    assert first.machine_type == "fan"
    assert first.machine_id == "id_00"
    assert first.snr == "6"
    assert first.path.startswith("6_dB_fan/fan/id_00/")


def test_discover_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover(tmp_path / "nope")


def test_split_keeps_anomalies_out_of_training(mimii_root):
    recs = split(discover(mimii_root), val_fraction=0.25, seed=1)
    for r in recs:
        if r.is_anomalous:
            assert r.split == "test"

    counts = Counter((r.machine_id, r.split, r.label) for r in recs)
    # id_00: 4 abnormal -> 4 normal in test, 16 left -> 4 val, 12 train
    assert counts[("id_00", "test", "normal")] == 4
    assert counts[("id_00", "val", "normal")] == 4
    assert counts[("id_00", "train", "normal")] == 12
    # id_02: 8 abnormal but only 10 normals -> at most 5 normals in test
    assert counts[("id_02", "test", "normal")] == 5


def test_split_is_deterministic(mimii_root):
    recs = discover(mimii_root)
    assert split(recs, seed=3) == split(recs, seed=3)
    assert split(recs, seed=3) != split(recs, seed=4)


def test_manifest_round_trip(mimii_root, tmp_path):
    recs = split(discover(mimii_root))
    path = tmp_path / "splits" / "fan.csv"
    write_manifest(recs, path)
    assert read_manifest(path) == recs


def test_resolve_blocks_path_traversal(tmp_path):
    evil = Recording("../../etc/passwd", "fan", "id_00", "normal")
    with pytest.raises(ValueError, match="escapes"):
        resolve(tmp_path, evil)


def test_select_filters(mimii_root):
    recs = split(discover(mimii_root))
    train = select(recs, split="train", group="fan/id_02")
    assert train
    assert all(r.split == "train" and r.machine_id == "id_02" for r in train)
