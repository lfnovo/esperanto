from types import SimpleNamespace

import pytest

from tests.release_helpers import mistral_test_voice, ollama_has_model


def test_ollama_exact_model_and_default_tag():
    assert ollama_has_model(["nomic-embed-text:latest"], "nomic-embed-text")
    assert ollama_has_model(["qwen3.5:9b"], "qwen3.5:9b")
    assert not ollama_has_model(["qwen3:32b-q4", "other/qwen3:32b"], "qwen3:32b")
    assert not ollama_has_model([], "qwen3:32b")


def test_mistral_voice_is_independent_of_order(monkeypatch):
    monkeypatch.delenv("MISTRAL_TTS_VOICE_ID", raising=False)
    catalog = {"a": SimpleNamespace(name="Other"), "b": SimpleNamespace(name="Paul - Sad")}
    assert mistral_test_voice(catalog) == "b"
    assert mistral_test_voice(dict(reversed(catalog.items()))) == "b"
    with pytest.raises(ValueError, match="MISTRAL_TTS_VOICE_ID"):
        mistral_test_voice({})
    monkeypatch.setenv("MISTRAL_TTS_VOICE_ID", "a")
    assert mistral_test_voice(catalog) == "a"
    with pytest.raises(ValueError, match="absent"):
        mistral_test_voice({"b": catalog["b"]})
