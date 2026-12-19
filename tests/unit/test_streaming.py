import numpy as np
import pytest

from echo.config import Config
from echo.datasets.synthetic import inject_fault, machine_profile, machine_sound
from echo.inference.streaming import Alarm, LiveProfile, LiveSession, StreamingDetector

SR = 16_000


def constant_scorer(value):
    def score(spec):
        return np.full(len(spec), value), None

    return score


def test_alarm_hysteresis():
    alarm = Alarm(trigger=2, release=3)
    pattern = [1, 0, 1, 1, 0, 1, 0, 0, 0, 1]
    states = [alarm.update(bool(x)) for x in pattern]
    assert states == [False, False, False, True, True, True, True, True, False, False]


def test_streaming_matches_window_grid_regardless_of_chunking():
    cfg = Config()  # 1 s windows, 0.5 s hop
    audio = np.random.default_rng(0).standard_normal(3 * SR).astype(np.float32)

    one_go = StreamingDetector(cfg, constant_scorer(0.0), 1.0).feed(audio)
    det = StreamingDetector(cfg, constant_scorer(0.0), 1.0)
    chunked = [u for chunk in np.array_split(audio, 37) for u in det.feed(chunk)]

    assert [u.time for u in one_go] == [1.0, 1.5, 2.0, 2.5, 3.0]
    assert [u.time for u in chunked] == [u.time for u in one_go]


def test_streaming_raises_alarm():
    det = StreamingDetector(Config(), constant_scorer(5.0), threshold=1.0, alarm=Alarm(2, 2))
    updates = det.feed(np.zeros(2 * SR, dtype=np.float32))
    assert [u.alarm for u in updates] == [False, True, True]


def machine(seconds, rng, profile):
    return machine_sound(rng, seconds, SR, profile)


def test_live_profile_flags_injected_fault():
    rng = np.random.default_rng(1)
    profile = machine_profile(rng)
    cfg = Config.from_dict({"window": {"hop_seconds": 0.25}})

    session = LiveSession(cfg, learn_seconds=15)
    messages = session.feed(machine(15, rng, profile))
    assert messages[-1]["type"] == "ready"

    normal = session.feed(machine(5, rng, profile))  # new clip: different gain, same machine
    faulty, _ = inject_fault(machine(5, rng, profile), SR, rng, "whine", 1.0, 3.0, snr_db=-6.0)
    alarmed = session.feed(faulty)

    assert not any(m["alarm"] for m in normal)
    assert sum(m["alarm"] for m in alarmed) >= 5
    assert any(m["bands_hz"] for m in alarmed if m["alarm"])


def test_live_session_reports_progress():
    session = LiveSession(Config(), learn_seconds=10)
    msg = session.feed(np.zeros(5 * SR, dtype=np.float32))
    assert msg == [{"type": "learning", "progress": 0.5}]


def test_live_profile_needs_enough_audio():
    with pytest.raises(ValueError):
        LiveProfile().fit(np.zeros((5, 64, 32), dtype=np.float32))
    with pytest.raises(ValueError):
        LiveSession(Config(), learn_seconds=1)
