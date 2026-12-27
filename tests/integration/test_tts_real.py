"""Real integration tests for text-to-speech - these call actual APIs.

These tests verify that speech generation works correctly with real API calls.
They require API keys to be configured in the environment.

Run with: uv run pytest tests/integration/test_tts_real.py -v -s -m release
"""

import asyncio
import os

import pytest

from esperanto import AIFactory

# =============================================================================
# Test Configuration
# =============================================================================

TEST_TEXT = "Hello, Esperanto."


# =============================================================================
# OpenAI Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not configured",
)
class TestOpenAITTS:
    """Real integration tests for OpenAI text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech("openai", "tts-1")
        response = model.generate_speech(TEST_TEXT, voice="alloy")
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech("openai", "tts-1")

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice="alloy")

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not configured",
)
class TestOpenAIRealtimeTTS:
    """Real tests for a Realtime model under the `openai` provider (#365).

    The main risk raised in #351 is the conversational model answering the
    text instead of reading it, so one test reads a question aloud and
    transcribes the audio back.
    """

    MODEL = "gpt-realtime-2.1-mini"
    QUESTION = "What is the capital of France?"

    def _model(self):
        return AIFactory.create_text_to_speech("openai", self.MODEL)

    @staticmethod
    def _assert_mp3(response):
        assert response.content_type == "audio/mp3"
        data = response.audio_data
        assert data[:3] == b"ID3" or (data[0] == 0xFF and data[1] & 0xE0 == 0xE0)

    @staticmethod
    def _assert_wav(response):
        assert response.content_type == "audio/wav"
        assert response.audio_data[:4] == b"RIFF"
        assert response.duration and response.duration > 0.3

    def test_sync_mp3(self):
        pytest.importorskip("lameenc", reason='needs the "mp3" extra')
        self._assert_mp3(self._model().generate_speech(TEST_TEXT, voice="alloy"))

    def test_sync_wav(self):
        response = self._model().generate_speech(
            TEST_TEXT, voice="alloy", response_format="wav"
        )
        self._assert_wav(response)

    def test_async_mp3(self):
        pytest.importorskip("lameenc", reason='needs the "mp3" extra')
        model = self._model()

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice="alloy")

        self._assert_mp3(asyncio.run(_run()))

    def test_async_wav(self):
        model = self._model()

        async def _run() -> object:
            return await model.agenerate_speech(
                TEST_TEXT, voice="alloy", response_format="wav"
            )

        self._assert_wav(asyncio.run(_run()))

    def test_reads_a_question_instead_of_answering_it(self, tmp_path):
        target = tmp_path / "question.wav"
        self._model().generate_speech(
            self.QUESTION, voice="alloy", response_format="wav", output_file=target
        )
        stt = AIFactory.create_speech_to_text("openai", "whisper-1")
        heard = stt.transcribe(str(target)).text.lower()
        assert "capital of france" in heard, heard
        assert "paris" not in heard, heard


# =============================================================================
# ElevenLabs Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("ELEVENLABS_API_KEY"),
    reason="ELEVENLABS_API_KEY not configured",
)
class TestElevenLabsTTS:
    """Real integration tests for ElevenLabs text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech("elevenlabs")
        voice = list(model.available_voices.keys())[0]
        response = model.generate_speech(TEST_TEXT, voice=voice)
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech("elevenlabs")
        voice = list(model.available_voices.keys())[0]

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice=voice)

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# Google Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="GOOGLE_API_KEY or GEMINI_API_KEY not configured",
)
class TestGoogleTTS:
    """Real integration tests for Google text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech(
            "google",
            config={"api_key": os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")},
        )
        response = model.generate_speech(TEST_TEXT, voice="achernar")
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech(
            "google",
            config={"api_key": os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")},
        )

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice="achernar")

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# Vertex Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (
        os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        and (os.getenv("VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT"))
    ),
    reason="Vertex TTS requires GOOGLE_APPLICATION_CREDENTIALS and a project env var (VERTEX_PROJECT or GOOGLE_CLOUD_PROJECT)",
)
class TestVertexTTS:
    """Real integration tests for Vertex AI text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech("vertex")
        response = model.generate_speech(TEST_TEXT, voice="en-US-Standard-A")
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech("vertex")

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice="en-US-Standard-A")

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# Azure Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (
        (os.getenv("AZURE_OPENAI_API_KEY_TTS") or os.getenv("AZURE_OPENAI_API_KEY"))
        and (os.getenv("AZURE_OPENAI_ENDPOINT_TTS") or os.getenv("AZURE_OPENAI_ENDPOINT"))
        and (os.getenv("AZURE_OPENAI_API_VERSION_TTS") or os.getenv("AZURE_OPENAI_API_VERSION"))
        and os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_TTS")
    ),
    reason="Azure TTS requires API key, endpoint, API version, and deployment name (AZURE_OPENAI_DEPLOYMENT_NAME_TTS) — different Azure subscriptions vary in which deployments exist",
)
class TestAzureTTS:
    """Real integration tests for Azure text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_TTS"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_TTS") or os.getenv("AZURE_OPENAI_API_KEY"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_TTS") or os.getenv("AZURE_OPENAI_ENDPOINT"),
            },
        )
        response = model.generate_speech(TEST_TEXT, voice="alloy")
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_TTS"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_TTS") or os.getenv("AZURE_OPENAI_API_KEY"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_TTS") or os.getenv("AZURE_OPENAI_ENDPOINT"),
            },
        )

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice="alloy")

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# xAI Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("XAI_API_KEY"),
    reason="XAI_API_KEY not configured",
)
class TestXAITTS:
    """Real integration tests for xAI text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech("xai")
        response = model.generate_speech(TEST_TEXT, voice="eve")
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech("xai")

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice="eve")

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# MiniMax Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("MINIMAX_API_KEY"),
    reason="MINIMAX_API_KEY not configured",
)
class TestMiniMaxTTS:
    """Real integration tests for MiniMax text-to-speech."""

    def test_sync_generate_speech(self):
        model = AIFactory.create_text_to_speech("minimax", "speech-2.8-hd")
        response = model.generate_speech(
            TEST_TEXT,
            voice="English_Graceful_Lady",
            language_boost="English",
        )
        assert response.audio_data
        assert response.content_type.startswith("audio/")
        assert response.provider == "minimax"

    def test_async_agenerate_speech(self):
        model = AIFactory.create_text_to_speech("minimax", "speech-2.8-hd")

        async def _run() -> object:
            return await model.agenerate_speech(
                TEST_TEXT,
                voice="English_Graceful_Lady",
                language_boost="English",
            )

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")
        assert response.provider == "minimax"


# =============================================================================
# Mistral Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("MISTRAL_API_KEY"),
    reason="MISTRAL_API_KEY not configured",
)
class TestMistralTTS:
    """Real integration tests for Mistral text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech("mistral")
        voice = list(model.available_voices.keys())[0]
        response = model.generate_speech(TEST_TEXT, voice=voice)
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech("mistral")
        voice = list(model.available_voices.keys())[0]

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, voice=voice)

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# Deepgram Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("DEEPGRAM_API_KEY"),
    reason="DEEPGRAM_API_KEY not configured",
)
class TestDeepgramTTS:
    """Real integration tests for Deepgram text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation."""
        model = AIFactory.create_text_to_speech("deepgram", "aura-2-thalia-en")
        response = model.generate_speech(TEST_TEXT)
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation."""
        model = AIFactory.create_text_to_speech("deepgram", "aura-2-thalia-en")

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT)

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# OpenRouter Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not configured",
)
class TestOpenRouterTTS:
    """Real integration tests for OpenRouter text-to-speech.

    Uses the provider defaults (``microsoft/mai-voice-2`` + ``en-US-AvaNeural``),
    which exercises the zero-config path end to end.
    """

    def test_sync_generate_speech(self):
        """Test sync speech generation with default model and voice."""
        model = AIFactory.create_text_to_speech("openrouter")
        response = model.generate_speech(TEST_TEXT)
        assert response.audio_data
        assert response.content_type.startswith("audio/")
        assert response.provider == "openrouter"

    def test_async_agenerate_speech(self):
        """Test async speech generation with default model and voice."""
        model = AIFactory.create_text_to_speech("openrouter")

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT)

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")


# =============================================================================
# OpenAI-Compatible Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (os.getenv("OPENAI_COMPATIBLE_BASE_URL_TTS") or os.getenv("OPENAI_COMPATIBLE_BASE_URL")),
    reason="OpenAI-compatible TTS requires OPENAI_COMPATIBLE_BASE_URL_TTS or OPENAI_COMPATIBLE_BASE_URL",
)
class TestOpenAICompatibleTTS:
    """Real integration tests for OpenAI-compatible text-to-speech."""

    def test_sync_generate_speech(self):
        """Test sync speech generation.

        Uses the provider's default voice rather than hardcoding 'alloy', so
        non-OpenAI-mimicking endpoints (which don't have an 'alloy' voice)
        still work. Override via OPENAI_COMPATIBLE_TTS_VOICE if the default
        voice is not appropriate for the configured backend.
        """
        voice_override = os.getenv("OPENAI_COMPATIBLE_TTS_VOICE")
        kwargs = {"voice": voice_override} if voice_override else {}
        model = AIFactory.create_text_to_speech(
            "openai-compatible",
            config={"base_url": os.getenv("OPENAI_COMPATIBLE_BASE_URL_TTS") or os.getenv("OPENAI_COMPATIBLE_BASE_URL")},
        )
        response = model.generate_speech(TEST_TEXT, **kwargs)
        assert response.audio_data
        assert response.content_type.startswith("audio/")

    def test_async_agenerate_speech(self):
        """Test async speech generation. See sync variant for voice handling notes."""
        voice_override = os.getenv("OPENAI_COMPATIBLE_TTS_VOICE")
        kwargs = {"voice": voice_override} if voice_override else {}
        model = AIFactory.create_text_to_speech(
            "openai-compatible",
            config={"base_url": os.getenv("OPENAI_COMPATIBLE_BASE_URL_TTS") or os.getenv("OPENAI_COMPATIBLE_BASE_URL")},
        )

        async def _run() -> object:
            return await model.agenerate_speech(TEST_TEXT, **kwargs)

        response = asyncio.run(_run())
        assert response.audio_data
        assert response.content_type.startswith("audio/")
