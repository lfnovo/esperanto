"""Offline-testable selectors for release fixtures."""

import os


def ollama_has_model(tags, name):
    def canonical(tag):
        return tag if ":" in tag.rsplit("/", 1)[-1] else tag + ":latest"

    return any(canonical(tag) == canonical(name) for tag in tags)


def mistral_test_voice(voices):
    """Use a known preset for voxtral-mini-tts-2603, independent of catalog order."""
    configured = os.getenv("MISTRAL_TTS_VOICE_ID")
    if configured:
        if configured not in voices:
            raise ValueError("MISTRAL_TTS_VOICE_ID is absent from the voice catalog")
        return configured
    matches = [key for key, voice in voices.items() if voice.name == "Paul - Sad"]
    if len(matches) != 1:
        raise ValueError("Set MISTRAL_TTS_VOICE_ID to a verified voice for this model")
    return matches[0]
