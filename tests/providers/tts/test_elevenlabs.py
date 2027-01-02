"""Tests for the ElevenLabs TTS provider."""
from unittest.mock import AsyncMock, Mock

import pytest

from esperanto.providers.tts.elevenlabs import ElevenLabsTextToSpeechModel


@pytest.fixture
def mock_httpx_response():
    """Mock httpx response for ElevenLabs API."""
    def create_audio_response():
        return b"test audio data"
    
    def create_voices_response():
        return {
            "voices": [
                {
                    "voice_id": "test-voice-1",
                    "name": "Test Voice",
                    "labels": {"gender": "female", "language": "en"},
                    "description": "A test voice",
                    "preview_url": "https://example.com/preview.mp3"
                }
            ]
        }
    
    return {
        "audio": create_audio_response,
        "voices": create_voices_response
    }


@pytest.fixture
def tts_model(mock_httpx_response, monkeypatch):
    """Create a TTS model instance with mocked clients."""
    # Set API key in environment for testing
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    
    model = ElevenLabsTextToSpeechModel(
        api_key="test-key",
        model_name="eleven_multilingual_v2"
    )
    
    # Mock the HTTP clients
    mock_client = Mock()
    mock_async_client = AsyncMock()
    
    def mock_post(url, **kwargs):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = mock_httpx_response["audio"]()
        return mock_response
    
    async def mock_async_post(url, **kwargs):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = mock_httpx_response["audio"]()
        return mock_response
    
    def mock_get(url, **kwargs):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_httpx_response["voices"]()
        return mock_response
    
    mock_client.post = mock_post
    mock_client.get = mock_get
    mock_async_client.post = mock_async_post
    
    model.client = mock_client
    model.async_client = mock_async_client
    
    return model


def test_init(tts_model):
    """Test model initialization."""
    assert tts_model.model_name == "eleven_multilingual_v2"
    assert tts_model.PROVIDER == "elevenlabs"
    assert tts_model.api_key == "test-key"


def test_generate_speech(tts_model):
    """Test synchronous speech generation."""
    # Test generation
    response = tts_model.generate_speech(
        text="Hello world",
        voice="test_voice"
    )

    assert response.audio_data == b"test audio data"
    assert response.content_type == "audio/mp3"
    assert response.model == "eleven_multilingual_v2"
    assert response.voice == "test_voice"
    assert response.provider == "elevenlabs"


@pytest.mark.asyncio
async def test_agenerate_speech(tts_model):
    """Test asynchronous speech generation."""
    # Test generation
    response = await tts_model.agenerate_speech(
        text="Hello world",
        voice="test_voice"
    )

    assert response.audio_data == b"test audio data"
    assert response.content_type == "audio/mp3"
    assert response.model == "eleven_multilingual_v2"
    assert response.voice == "test_voice"
    assert response.provider == "elevenlabs"


def test_available_voices(tts_model):
    """Test getting available voices."""
    # Test getting voices
    voices = tts_model.available_voices
    assert len(voices) == 1
    assert voices["test-voice-1"].name == "Test Voice"
    assert voices["test-voice-1"].id == "test-voice-1"
    assert voices["test-voice-1"].gender == "FEMALE"
    assert voices["test-voice-1"].language_code == "en"
    assert voices["test-voice-1"].description == "A test voice"
    assert voices["test-voice-1"].preview_url == "https://example.com/preview.mp3"


def _capture_payloads(tts_model):
    payloads = []

    def mock_post(url, **kwargs):
        payloads.append(kwargs["json"])
        response = Mock()
        response.status_code = 200
        response.content = b"test audio data"
        return response

    async def mock_async_post(url, **kwargs):
        return mock_post(url, **kwargs)

    tts_model.client.post = mock_post
    tts_model.async_client.post = mock_async_post
    return payloads


SPEAKERS = [
    {"speaker": "Joe", "voice": "voice-joe"},
    {"speaker": "Jane", "voice": "voice-jane"},
]


def test_multi_speaker_uses_the_instance_model(tts_model):
    """The request carries the model the instance was created with (#576)."""
    payloads = _capture_payloads(tts_model)

    tts_model.generate_multi_speaker_speech(
        text="Joe: Hello\nJane: Hi", speaker_configs=SPEAKERS
    )

    assert payloads[0]["model_id"] == "eleven_multilingual_v2"
    assert payloads[0]["inputs"] == [
        {"text": "Hello", "voice_id": "voice-joe"},
        {"text": "Hi", "voice_id": "voice-jane"},
    ]


@pytest.mark.asyncio
async def test_agenerate_multi_speaker_uses_the_instance_model(tts_model):
    payloads = _capture_payloads(tts_model)

    await tts_model.agenerate_multi_speaker_speech(
        text="Joe: Hello\nJane: Hi", speaker_configs=SPEAKERS
    )

    assert payloads[0]["model_id"] == "eleven_multilingual_v2"
    assert payloads[0]["inputs"] == [
        {"text": "Hello", "voice_id": "voice-joe"},
        {"text": "Hi", "voice_id": "voice-jane"},
    ]


def test_multi_speaker_model_id_argument_still_wins(tts_model):
    payloads = _capture_payloads(tts_model)

    tts_model.generate_multi_speaker_speech(
        text="Joe: Hello", speaker_configs=SPEAKERS, model_id="eleven_v3"
    )

    assert payloads[0]["model_id"] == "eleven_v3"


def test_multi_speaker_refuses_an_unknown_speaker(tts_model):
    """A typo in a speaker name is an error, not a silently missing speaker (#576)."""
    payloads = _capture_payloads(tts_model)

    with pytest.raises(ValueError, match="line 2 names the unknown speaker 'Jone'"):
        tts_model.generate_multi_speaker_speech(
            text="Joe: Hello\nJone: Hi", speaker_configs=SPEAKERS
        )

    assert payloads == []


def test_multi_speaker_refuses_a_line_without_a_speaker(tts_model):
    payloads = _capture_payloads(tts_model)

    with pytest.raises(ValueError, match="line 2 has no ':' after the speaker"):
        tts_model.generate_multi_speaker_speech(
            text="Joe: Hello\nand a line with nobody", speaker_configs=SPEAKERS
        )

    assert payloads == []


def test_multi_speaker_blank_lines_are_ignored(tts_model):
    payloads = _capture_payloads(tts_model)

    tts_model.generate_multi_speaker_speech(
        text="Joe: Hello\n\nJane: Hi\n", speaker_configs=SPEAKERS
    )

    assert len(payloads[0]["inputs"]) == 2


def test_multi_speaker_line_numbers_count_from_the_first_line(tts_model):
    """A leading blank line does not shift the number in the error."""
    with pytest.raises(ValueError, match="line 3 names the unknown speaker 'Jone'"):
        tts_model.generate_multi_speaker_speech(
            text="\nJoe: Hello\nJone: Hi", speaker_configs=SPEAKERS
        )
