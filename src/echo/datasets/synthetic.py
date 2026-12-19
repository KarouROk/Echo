"""Synthetic machine recordings with injected faults at known times.

MIMII labels a whole 10 s clip as normal or abnormal but never says *when*
the fault is audible, so localisation can't be measured on it directly.
This module generates machine-like audio and injects faults at known
positions, which gives ground-truth segments for the localisation metrics
(and a dataset small enough to run the whole pipeline in CI).

Fault types, loosely modelled on common mechanical failures:

- ``click``: periodic impulses, like a damaged bearing or a loose part
- ``whine``: a narrow high-pitched tone that drifts, like gear wear
- ``rub``: amplitude-modulated band of noise, like friction or a rubbing belt
- ``knock``: irregular low-frequency thumps
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

FAULTS = ("click", "whine", "rub", "knock")


@dataclass(frozen=True)
class FaultEvent:
    path: str  # recording path relative to the dataset root
    kind: str
    start: float
    end: float


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)) + 1e-12)


def _bandpass(x: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    sos = butter(4, [low, min(high, sr / 2 - 1)], btype="band", fs=sr, output="sos")
    return sosfilt(sos, x)


def pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    noise = np.fft.irfft(spectrum, n)
    return noise / _rms(noise)


def machine_sound(rng: np.random.Generator, seconds: float, sr: int, profile: dict) -> np.ndarray:
    """A rotating machine: a hum with harmonics, slow speed wobble and noise.

    ``profile`` fixes the character of one machine (fundamental, harmonic
    weights, noise level) so every clip of the same machine sounds alike.
    """
    n = int(seconds * sr)
    t = np.arange(n) / sr
    wobble = 1 + 0.004 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t + rng.uniform(0, 6.3))
    phase = 2 * np.pi * np.cumsum(profile["f0"] * wobble) / sr

    hum = sum(w * np.sin(k * phase + rng.uniform(0, 6.3)) for k, w in profile["harmonics"])
    noise = _bandpass(pink_noise(rng, n), sr, 50, 7_000)
    wave = hum / _rms(hum) + profile["noise"] * noise
    gain = 0.1 * 10 ** (rng.normal(0, 0.5) / 20)  # small loudness variation between clips
    return (gain * wave / _rms(wave)).astype(np.float32)


def machine_profile(rng: np.random.Generator) -> dict:
    return {
        "f0": rng.uniform(40, 160),
        "harmonics": [(k, rng.uniform(0.2, 1.0) / k) for k in range(1, 9)],
        "noise": rng.uniform(0.3, 0.8),
    }


def fault_signal(rng: np.random.Generator, kind: str, n: int, sr: int) -> np.ndarray:
    """Unit-RMS fault sound of ``n`` samples."""
    t = np.arange(n) / sr
    if kind == "click":
        rate = rng.uniform(8, 25)
        impulses = np.zeros(n)
        impulses[(np.arange(0, t[-1], 1 / rate) * sr).astype(int)] = 1.0
        ring = np.exp(-t[: int(0.01 * sr)] / 0.002) * np.sin(
            2 * np.pi * rng.uniform(2e3, 5e3) * t[: int(0.01 * sr)]
        )
        sig = np.convolve(impulses, ring)[:n]
    elif kind == "whine":
        f = rng.uniform(1_500, 5_000) * (1 + 0.02 * np.sin(2 * np.pi * 0.7 * t))
        sig = np.sin(2 * np.pi * np.cumsum(f) / sr)
    elif kind == "rub":
        low = rng.uniform(600, 2_000)
        band = _bandpass(rng.standard_normal(n), sr, low, low * 2)
        sig = band * (1.2 + np.sin(2 * np.pi * rng.uniform(2, 6) * t))
    elif kind == "knock":
        sig = np.zeros(n)
        thump = np.exp(-t[: int(0.06 * sr)] / 0.015) * np.sin(2 * np.pi * 80 * t[: int(0.06 * sr)])
        for start in rng.choice(
            max(1, n - len(thump)), size=max(1, int(n / sr * 4)), replace=False
        ):
            sig[start : start + len(thump)] += thump[: n - start]
    else:
        raise ValueError(f"unknown fault: {kind!r}")
    return sig / _rms(sig)


def inject_fault(
    wave: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    kind: str,
    start: float,
    duration: float,
    snr_db: float,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Add a fault ``snr_db`` relative to the machine's level; return (wave, (start, end)).

    Short fades at both ends avoid creating a click at the boundaries that
    would make the fault trivially easy to find.
    """
    i0 = int(start * sr)
    i1 = min(len(wave), i0 + int(duration * sr))
    fault = fault_signal(rng, kind, i1 - i0, sr)

    fade = min(int(0.02 * sr), (i1 - i0) // 2)
    envelope = np.ones(i1 - i0)
    envelope[:fade] = np.linspace(0, 1, fade)
    envelope[len(envelope) - fade :] = np.linspace(1, 0, fade)

    out = wave.copy()
    out[i0:i1] += (_rms(wave) * 10 ** (snr_db / 20) * fault * envelope).astype(np.float32)
    return out, (i0 / sr, i1 / sr)


def make_dataset(
    root: str | Path,
    machine_type: str = "synthetic_fan",
    n_machines: int = 2,
    n_normal: int = 60,
    n_abnormal: int = 20,
    seconds: float = 10.0,
    sr: int = 16_000,
    snr_db: tuple[float, float] = (-12.0, 0.0),
    seed: int = 0,
) -> list[FaultEvent]:
    """Write a MIMII-shaped dataset and ``events.csv`` with fault positions."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    events = []

    for m in range(n_machines):
        profile = machine_profile(rng)
        machine_dir = root / machine_type / f"id_{m:02d}"
        for label, count in [("normal", n_normal), ("abnormal", n_abnormal)]:
            (machine_dir / label).mkdir(parents=True, exist_ok=True)
            for i in range(count):
                wave = machine_sound(rng, seconds, sr, profile)
                rel = f"{machine_type}/id_{m:02d}/{label}/{i:08d}.wav"
                if label == "abnormal":
                    kind = str(rng.choice(FAULTS))
                    duration = rng.uniform(0.5, min(3.0, seconds / 2))
                    start = rng.uniform(0, seconds - duration)
                    wave, (s, e) = inject_fault(
                        wave, sr, rng, kind, start, duration, rng.uniform(*snr_db)
                    )
                    events.append(FaultEvent(rel, kind, round(s, 4), round(e, 4)))
                peak = np.abs(wave).max()
                if peak > 0.99:  # keep the file within [-1, 1] without clipping
                    wave = wave * (0.99 / peak)
                sf.write(root / rel, wave, sr, subtype="PCM_16")

    write_events(events, root / "events.csv")
    return events


def write_events(events: list[FaultEvent], path: Path) -> None:
    with Path(path).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "kind", "start", "end"])
        writer.writerows((e.path, e.kind, e.start, e.end) for e in events)


def read_events(path: str | Path) -> dict[str, list[tuple[float, float]]]:
    """Map each recording path to its list of (start, end) fault intervals."""
    events: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            events[row["path"]].append((float(row["start"]), float(row["end"])))
    return dict(events)
