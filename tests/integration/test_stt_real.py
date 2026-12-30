"""Real integration tests for speech-to-text - these call actual APIs.

These tests verify that transcription works correctly with real API calls.
They require API keys to be configured in the environment.

Run with: uv run pytest tests/integration/test_stt_real.py -v -s -m release
"""

import asyncio
import os
from pathlib import Path

import pytest

from esperanto import AIFactory

# =============================================================================
# Test Configuration
# =============================================================================

EXPECTED_TRANSCRIPT_FRAGMENT = "Supernova"
SAMPLE_AUDIO = Path(__file__).parent.parent / "fixtures" / "sample.mp3"


def _assert_transcribed(text: str) -> None:
    """Assert the sample audio was transcribed, tolerating ASR word-splitting.

    Providers legitimately disagree on whether a spoken brand name is one word
    or two — Google returns "super nova" where OpenAI returns "Supernova". A
    plain substring check turns that into an intermittent failure that says
    nothing about the library, so compare with whitespace and punctuation
    stripped.
    """
    def _normalize(value: str) -> str:
        return "".join(ch for ch in value.lower() if ch.isalnum())

    assert _normalize(EXPECTED_TRANSCRIPT_FRAGMENT) in _normalize(text), (
        f"Expected {EXPECTED_TRANSCRIPT_FRAGMENT!r} in transcript, got: {text!r}"
    )


# =============================================================================
# OpenAI Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not configured",
)
class TestOpenAISTT:
    """Real integration tests for OpenAI speech-to-text."""

    def test_sync_transcribe(self):
        """Test sync transcription with file-path input."""
        model = AIFactory.create_speech_to_text("openai", "whisper-1")
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_sync_transcribe_binary_io(self):
        """Test sync transcription with BinaryIO input."""
        model = AIFactory.create_speech_to_text("openai", "whisper-1")
        with open(SAMPLE_AUDIO, "rb") as f:
            result = model.transcribe(f)
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription with file-path input."""
        model = AIFactory.create_speech_to_text("openai", "whisper-1")

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)

    def test_async_atranscribe_binary_io(self):
        """Test async transcription with BinaryIO input."""
        model = AIFactory.create_speech_to_text("openai", "whisper-1")

        async def _run() -> object:
            with open(SAMPLE_AUDIO, "rb") as f:
                return await model.atranscribe(f)

        result = asyncio.run(_run())
        _assert_transcribed(result.text)

    def test_sync_transcribe_whisper_returns_segments(self):
        """Whisper opts into verbose_json, so segments and duration come back."""
        model = AIFactory.create_speech_to_text("openai", "whisper-1")
        result = model.transcribe(str(SAMPLE_AUDIO))

        _assert_transcribed(result.text)
        assert result.segments, "Whisper should return timestamped segments"
        assert result.duration is not None

    def test_sync_transcribe_non_whisper_model(self):
        """A non-Whisper model must transcribe rather than 400 on the format.

        These models reject response_format=verbose_json, so Esperanto has to
        send json instead. The whisper-1 tests above can't catch a regression
        here — that's how #269 shipped. Segments and duration are legitimately
        absent from a json payload.
        """
        model = AIFactory.create_speech_to_text("openai", "gpt-4o-mini-transcribe")
        result = model.transcribe(str(SAMPLE_AUDIO))

        _assert_transcribed(result.text)
        assert result.segments is None
        assert result.duration is None


# =============================================================================
# Groq Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY not configured",
)
class TestGroqSTT:
    """Real integration tests for Groq speech-to-text."""

    def test_sync_transcribe(self):
        """Test sync transcription."""
        model = AIFactory.create_speech_to_text("groq", "whisper-large-v3")
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription."""
        model = AIFactory.create_speech_to_text("groq", "whisper-large-v3")

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)


# =============================================================================
# Google Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="GOOGLE_API_KEY or GEMINI_API_KEY not configured",
)
class TestGoogleSTT:
    """Real integration tests for Google speech-to-text."""

    def test_sync_transcribe(self):
        """Test sync transcription."""
        model = AIFactory.create_speech_to_text(
            "google",
            "gemini-3.5-flash-lite",
            config={"api_key": os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")},
        )
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription."""
        model = AIFactory.create_speech_to_text(
            "google",
            "gemini-3.5-flash-lite",
            config={"api_key": os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")},
        )

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)


# =============================================================================
# Azure Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (
        (os.getenv("AZURE_OPENAI_API_KEY_STT") or os.getenv("AZURE_OPENAI_API_KEY"))
        and (os.getenv("AZURE_OPENAI_ENDPOINT_STT") or os.getenv("AZURE_OPENAI_ENDPOINT"))
        and (os.getenv("AZURE_OPENAI_API_VERSION_STT") or os.getenv("AZURE_OPENAI_API_VERSION"))
    ),
    reason="Azure STT requires API key, endpoint, and API version (AZURE_OPENAI_API_KEY[_STT] + AZURE_OPENAI_ENDPOINT[_STT] + AZURE_OPENAI_API_VERSION[_STT])",
)
class TestAzureSTT:
    """Real integration tests for Azure speech-to-text."""

    def test_sync_transcribe(self):
        """Test sync transcription."""
        model = AIFactory.create_speech_to_text(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_STT", "whisper-1"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_STT"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_STT"),
            },
        )
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription."""
        model = AIFactory.create_speech_to_text(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_STT", "whisper-1"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_STT"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_STT"),
            },
        )

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)

    @pytest.mark.release_skipif(
        lambda: not os.getenv("AZURE_OPENAI_DEPLOYMENT_STT_TRANSCRIBE"),
        reason="Set AZURE_OPENAI_DEPLOYMENT_STT_TRANSCRIBE to a gpt-4o-*-transcribe deployment to cover #263",
    )
    def test_sync_transcribe_non_whisper_deployment(self):
        """A gpt-4o-*-transcribe deployment must transcribe, not 400.

        Azure serves that family through the same deployment API and it rejects
        response_format=verbose_json, which Azure used to hardcode (#263).
        Opt in by pointing AZURE_OPENAI_DEPLOYMENT_STT_TRANSCRIBE at such a
        deployment — the whisper-1 tests above cannot catch this.
        """
        model = AIFactory.create_speech_to_text(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_STT_TRANSCRIBE"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_STT"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_STT"),
            },
        )
        result = model.transcribe(str(SAMPLE_AUDIO))

        _assert_transcribed(result.text)
        assert result.segments is None
        assert result.duration is None


# =============================================================================
# Mistral Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("MISTRAL_API_KEY"),
    reason="MISTRAL_API_KEY not configured",
)
class TestMistralSTT:
    """Real integration tests for Mistral speech-to-text."""

    def test_sync_transcribe(self):
        """Test sync transcription."""
        model = AIFactory.create_speech_to_text("mistral", "voxtral-mini-latest")
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription."""
        model = AIFactory.create_speech_to_text("mistral", "voxtral-mini-latest")

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)


# =============================================================================
# ElevenLabs Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("ELEVENLABS_API_KEY"),
    reason="ELEVENLABS_API_KEY not configured",
)
class TestElevenLabsSTT:
    """Real integration tests for ElevenLabs speech-to-text (Scribe)."""

    def test_default_model_is_scribe_v2(self):
        """The default model resolves to the latest Scribe (scribe_v2)."""
        model = AIFactory.create_speech_to_text("elevenlabs")
        assert model.get_model_name() == "scribe_v2"

    def test_sync_transcribe(self):
        """Test sync transcription (default model = scribe_v2)."""
        model = AIFactory.create_speech_to_text("elevenlabs")
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_sync_transcribe_scribe_v2_explicit(self):
        """Explicit scribe_v2 model_id transcribes the sample."""
        model = AIFactory.create_speech_to_text("elevenlabs", "scribe_v2")
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription (default model = scribe_v2)."""
        model = AIFactory.create_speech_to_text("elevenlabs")

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)


# =============================================================================
# OpenAI-Compatible Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (os.getenv("OPENAI_COMPATIBLE_BASE_URL_STT") or os.getenv("OPENAI_COMPATIBLE_BASE_URL")),
    reason="OpenAI-compatible STT requires OPENAI_COMPATIBLE_BASE_URL_STT or OPENAI_COMPATIBLE_BASE_URL",
)
class TestOpenAICompatibleSTT:
    """Real integration tests for OpenAI-compatible speech-to-text."""

    def test_sync_transcribe(self):
        """Test sync transcription."""
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL_STT") or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        model = AIFactory.create_speech_to_text(
            "openai-compatible",
            "whisper-1",
            config={"base_url": base_url},
        )
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription."""
        model = AIFactory.create_speech_to_text(
            "openai-compatible",
            "whisper-1",
            config={"base_url": os.getenv("OPENAI_COMPATIBLE_BASE_URL_STT") or os.getenv("OPENAI_COMPATIBLE_BASE_URL")},
        )

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)


# =============================================================================
# OpenRouter Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not configured",
)
class TestOpenRouterSTT:
    """Real integration tests for OpenRouter speech-to-text."""

    MODEL = "openai/whisper-1"

    def test_sync_transcribe(self):
        """Test sync transcription with file-path input."""
        model = AIFactory.create_speech_to_text("openrouter", self.MODEL)
        result = model.transcribe(str(SAMPLE_AUDIO))
        _assert_transcribed(result.text)
        assert result.provider == "openrouter"

    def test_sync_transcribe_binary_io(self):
        """Test sync transcription with BinaryIO input."""
        model = AIFactory.create_speech_to_text("openrouter", self.MODEL)
        with open(SAMPLE_AUDIO, "rb") as f:
            result = model.transcribe(f)
        _assert_transcribed(result.text)

    def test_async_atranscribe(self):
        """Test async transcription with file-path input."""
        model = AIFactory.create_speech_to_text("openrouter", self.MODEL)

        async def _run() -> object:
            return await model.atranscribe(str(SAMPLE_AUDIO))

        result = asyncio.run(_run())
        _assert_transcribed(result.text)


# =============================================================================
# SiliconFlow Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("SILICONFLOW_API_KEY"),
    reason="SILICONFLOW_API_KEY not configured",
)
class TestSiliconFlowSTT:
    """Real integration tests for SiliconFlow speech-to-text."""

    def test_sync_transcribe(self):
        model = AIFactory.create_speech_to_text("siliconflow")
        _assert_transcribed(model.transcribe(str(SAMPLE_AUDIO)).text)

    def test_async_atranscribe(self):
        model = AIFactory.create_speech_to_text("siliconflow")
        _assert_transcribed(asyncio.run(model.atranscribe(str(SAMPLE_AUDIO))).text)
