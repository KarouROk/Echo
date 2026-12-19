import numpy as np
import pytest
import soundfile as sf

from echo.audio import AudioError, load_audio, segment
from echo.audio.segmentation import window_starts


def test_load_audio_selects_channel(wav_file):
    wave = load_audio(wav_file, sample_rate=16_000, channel=0)
    assert wave.samples.dtype == np.float32
    assert wave.duration == pytest.approx(2.0)
    assert np.abs(wave.samples).max() == pytest.approx(0.5, abs=1e-3)


def test_load_audio_averages_channels(wav_file):
    mono = load_audio(wav_file, channel=None)
    left = load_audio(wav_file, channel=0)
    assert not np.allclose(mono.samples, left.samples)


def test_load_audio_resamples(wav_file):
    wave = load_audio(wav_file, sample_rate=8_000)
    assert wave.sample_rate == 8_000
    assert len(wave.samples) == 16_000


def test_load_audio_from_bytes(wav_file):
    wave = load_audio(wav_file.read_bytes())
    assert len(wave.samples) == 32_000


def test_load_audio_rejects_missing_channel(wav_file):
    with pytest.raises(AudioError, match="channel"):
        load_audio(wav_file, channel=5)


def test_load_audio_rejects_long_recording(wav_file):
    with pytest.raises(AudioError, match="limit"):
        load_audio(wav_file, max_duration=1.0)


def test_load_audio_rejects_garbage():
    with pytest.raises(AudioError, match="decode"):
        load_audio(b"definitely not a wav file")


def test_load_audio_rejects_empty(tmp_path):
    path = tmp_path / "empty.wav"
    sf.write(path, np.zeros(0), 16_000)
    with pytest.raises(AudioError):
        load_audio(path)


def test_window_starts_regular_grid():
    assert window_starts(10, window=4, hop=2).tolist() == [0, 2, 4, 6]


def test_window_starts_adds_end_aligned_window():
    # 0, 3 cover samples 0..6; one more window must end exactly at sample 9.
    assert window_starts(9, window=4, hop=3).tolist() == [0, 3, 5]


def test_window_starts_single_window():
    assert window_starts(4, window=4, hop=2).tolist() == [0]


def test_window_starts_rejects_short_signal():
    with pytest.raises(AudioError):
        window_starts(3, window=4, hop=2)


def test_segment_shapes_and_times():
    sr = 100
    samples = np.arange(250, dtype=np.float32)
    windows = segment(samples, sr, window_seconds=1.0, hop_seconds=0.5)
    assert windows.frames.shape == (4, 100)
    assert windows.starts.tolist() == [0.0, 0.5, 1.0, 1.5]
    assert windows.ends[-1] == pytest.approx(2.5)
    np.testing.assert_array_equal(windows.frames[1], samples[50:150])


@pytest.mark.parametrize("window, hop", [(1.0, 0.0), (0.0, 0.5), (0.5, 1.0)])
def test_segment_rejects_bad_parameters(window, hop):
    with pytest.raises(ValueError):
        segment(np.zeros(1000), 100, window, hop)
