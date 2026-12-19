# Datasets

## MIMII

[MIMII](https://zenodo.org/records/3384388) (Malfunctioning Industrial Machine Investigation and Inspection) contains recordings of four machine types (fan, pump, slider, valve), several machine IDs each, at -6, 0 and 6 dB SNR. Clips are 10 s, 16 kHz, 8 channels. Check the licence and attribution requirements on the dataset page before use.

Unzip the archives under `data/raw/mimii/`:

```text
data/raw/mimii/
  6_dB_fan/fan/id_00/normal/00000000.wav
  6_dB_fan/fan/id_00/abnormal/00000000.wav
  0_dB_pump/pump/id_02/...
```

`echo.datasets.mimii.discover` needs only the last four path components (`<type>/<id>/<label>/<file>.wav`) and reads the SNR from a parent folder like `6_dB_fan` if there is one. By default channel 0 is used; set `audio.channel = -1` in the config to average all eight.

### Split protocol

Per machine (`<type>/<id>`):

- test: every abnormal clip, plus the same number of normal clips (at most half of the normals)
- val: `val_fraction` of the remaining normal clips, used for thresholds and early stopping
- train: the rest of the normal clips

The split is seeded and written to a manifest CSV under `data/splits/`, so every experiment can point to the exact same files. Manifest paths are relative and checked not to escape the dataset root.

## Synthetic faults

MIMII labels clips, not moments, so it can't measure localisation. `echo-ad make-synthetic` writes a dataset with the same layout plus `events.csv`, which records the fault type and its start and end in seconds.

- Normal sound: a hum with 8 harmonics at a random fundamental (40–160 Hz), slow speed wobble, band-limited pink noise and small loudness changes between clips. Each machine ID has its own fixed profile.
- Faults: `click` (periodic ringing impulses), `whine` (drifting high tone), `rub` (amplitude-modulated noise band) and `knock` (irregular low thumps). Each lasts 0.5–3 s, at a random position, 0 to 12 dB below the machine level, with short fades so the boundaries don't click.

It is a controlled test bench, not a substitute for real recordings.
