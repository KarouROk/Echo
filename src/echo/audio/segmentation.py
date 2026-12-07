"""Split waveforms into deterministic time windows.

Future responsibilities:
- define window duration and hop length explicitly;
- handle final partial windows according to a documented policy;
- preserve each window's start/end time for later localisation.
"""
