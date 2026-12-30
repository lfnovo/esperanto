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


def _require_ollama_model(name):
    import httpx

    from tests.release_helpers import ollama_has_model

    url = (os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_API_BASE") or "http://localhost:11434").rstrip("/")
    try:
        response = httpx.get(f"{url}/api/tags", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError:
        pytest.skip("Ollama unavailable at the configured endpoint")
    tags = [entry["name"] for entry in response.json()["models"]]
    if not ollama_has_model(tags, name):
        pytest.skip(f"Ollama model {name} is not installed")
    return url


@pytest.fixture
def ollama_chat_model():
    from esperanto import AIFactory

    name = os.getenv("OLLAMA_TEST_MODEL") or "qwen3:32b"
    url = _require_ollama_model(name)
    return AIFactory.create_language("ollama", name, config={"base_url": url})


@pytest.fixture
def ollama_embedding_server():
    _require_ollama_model("nomic-embed-text")
