"""Coordinate the end-to-end prediction path for a new recording.

Future responsibilities:
- reuse the same loading, segmentation and feature transformations as training;
- load a selected trained model artefact;
- return documented recording-level and window-level scores.

Keep transport concerns such as HTTP request handling in ``api.py``.
"""
