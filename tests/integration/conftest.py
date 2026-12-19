import numpy as np
import pytest
import soundfile as sf

SR = 16_000


def _machine(rng: np.random.Generator, seconds: float, anomalous: bool) -> np.ndarray:
    """A hum with harmonics plus noise; anomalies add a loud high-pitched whine."""
    t = np.arange(int(seconds * SR)) / SR
    hum = sum(0.2 / k * np.sin(2 * np.pi * 120 * k * t + rng.uniform(0, 6)) for k in (1, 2, 3))
    wave = hum + 0.02 * rng.standard_normal(len(t))
    if anomalous:
        wave = wave + 0.3 * np.sin(2 * np.pi * 3_100 * t)
    return wave.astype(np.float32)


@pytest.fixture(scope="session")
def toy_mimii(tmp_path_factory):
    """Tiny MIMII-shaped dataset: one machine, 24 normal and 6 abnormal 3 s clips."""
    root = tmp_path_factory.mktemp("mimii")
    rng = np.random.default_rng(42)
    for label, n in [("normal", 24), ("abnormal", 6)]:
        folder = root / "6_dB_pump" / "pump" / "id_00" / label
        folder.mkdir(parents=True)
        for i in range(n):
            sf.write(folder / f"{i:08d}.wav", _machine(rng, 3.0, label == "abnormal"), SR)
    return root
