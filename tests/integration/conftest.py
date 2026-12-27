"""Conftest for integration tests - loads .env file."""

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def release_env():
    """Read local credentials only after a release test has been selected."""
    values = {}
    path = Path(__file__).resolve().parents[2] / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if sep and key and not key.startswith("#") and value:
                values.setdefault(key, value)
    return values


@pytest.fixture(autouse=True)
def check_release_requirements(request, monkeypatch):
    if request.node.get_closest_marker("release"):
        for key, value in request.getfixturevalue("release_env").items():
            if key not in os.environ:
                monkeypatch.setenv(key, value)
        for mark in request.node.iter_markers("release_skipif"):
            if mark.args[0]():
                pytest.skip(mark.kwargs["reason"])
