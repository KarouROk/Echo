"""Audio file input and waveform metadata validation.

Future responsibilities:
- read a supported audio file into a waveform representation;
- make sample rate, channel count and dtype explicit;
- validate unreadable, empty or malformed recordings.

This module will handle waveform I/O only. MFCC and spectrogram transforms
belong in ``echo.features``.
"""
