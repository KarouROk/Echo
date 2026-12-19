"""Tests for the installable Echo package."""

from importlib.metadata import version

from echo import __version__


def test_version_matches_package_metadata() -> None:
    assert __version__ == version("echo")
