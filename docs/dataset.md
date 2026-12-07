# Dataset notes

## Initial target: MIMII

MIMII (Malfunctioning Industrial Machine Investigation and Inspection) is the initial public dataset target for Echo. Consult the original dataset record and accompanying documentation before downloading or using recordings:

- Dataset record: <https://zenodo.org/records/3384388>

This repository does not include MIMII audio. Do not assume a local directory layout until you have inspected the copy you obtain.

## Before downloading

- Read the dataset description and verify the applicable license and attribution requirements.
- Choose one machine category and a small subset for the first experiments.
- Record the source URL, access date, selected subset and any preprocessing performed.
- Keep the original files under `data/raw/`; never overwrite them with processed files.
- Keep derived windows/features under `data/processed/` or in the configured artifact area.
- Keep manifests and split definitions traceable to the original recordings.

## Suggested local layout

```text
data/
  raw/         original downloaded recordings (not committed)
  interim/     validated/intermediate files (not committed)
  processed/  derived windows or features (not committed)
  splits/      local split/manifests as appropriate
```

The exact MIMII subdirectory structure and label interpretation must be confirmed from the downloaded dataset documentation. Do not hard-code assumptions before inspecting it.
