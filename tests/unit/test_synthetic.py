import numpy as np
import pytest
import soundfile as sf

from echo.datasets.mimii import discover
from echo.datasets.synthetic import (
    FAULTS,
    fault_signal,
    inject_fault,
    machine_profile,
    machine_sound,
    make_dataset,
    read_events,
)

SR = 16_000


@pytest.mark.parametrize("kind", FAULTS)
def test_fault_signal_is_unit_rms(rng, kind):
    sig = fault_signal(rng, kind, SR, SR)
    assert len(sig) == SR
    assert np.sqrt(np.mean(sig**2)) == pytest.approx(1.0, rel=1e-3)


def test_inject_fault_only_changes_the_event(rng):
    wave = machine_sound(rng, 4.0, SR, machine_profile(rng))
    out, (start, end) = inject_fault(wave, SR, rng, "whine", 1.0, 1.5, snr_db=0.0)
    assert (start, end) == (1.0, 2.5)
    np.testing.assert_array_equal(out[:SR], wave[:SR])
    np.testing.assert_array_equal(out[int(2.5 * SR) :], wave[int(2.5 * SR) :])
    assert not np.allclose(out[int(1.5 * SR) : 2 * SR], wave[int(1.5 * SR) : 2 * SR])


def test_make_dataset_layout_and_events(tmp_path):
    events = make_dataset(tmp_path, n_machines=2, n_normal=3, n_abnormal=2, seconds=2.0)
    recs = discover(tmp_path)
    assert len(recs) == 10
    assert {r.group for r in recs} == {"synthetic_fan/id_00", "synthetic_fan/id_01"}

    by_path = read_events(tmp_path / "events.csv")
    assert len(events) == 4
    assert set(by_path) == {r.path for r in recs if r.is_anomalous}
    for ((start, end),) in by_path.values():
        assert 0 <= start < end <= 2.0

    audio, sr = sf.read(tmp_path / recs[0].path)
    assert sr == SR and len(audio) == 2 * SR and np.abs(audio).max() <= 1.0


def test_make_dataset_is_reproducible(tmp_path):
    a = make_dataset(tmp_path / "a", n_machines=1, n_normal=1, n_abnormal=2, seconds=1.0, seed=5)
    b = make_dataset(tmp_path / "b", n_machines=1, n_normal=1, n_abnormal=2, seconds=1.0, seed=5)
    assert a == b
