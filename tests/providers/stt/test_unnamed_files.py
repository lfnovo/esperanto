"""File objects without a usable name, such as temporary files and web uploads."""

import io
import json
import tempfile

import httpx
import pytest

from esperanto import AIFactory

_AUDIO = b"RIFF mock audio"
_MULTIPART_PROVIDERS = ["openai", "groq", "azure", "mistral", "elevenlabs", "openai-compatible"]
_OTHER_PROVIDERS = ["deepgram", "google", "openrouter"]
_DEFAULT_FORMATS = {"deepgram": "audio/mpeg", "google": "audio/mp3", "openrouter": "mp3"}


def _spooled_in_memory():
    """Small web upload: ``UploadFile.file`` in FastAPI. Its name is None."""
    return tempfile.SpooledTemporaryFile(max_size=1024)


def _spooled_on_disk():
    """Large web upload, moved to disk. Its name is a file descriptor."""
    return tempfile.SpooledTemporaryFile(max_size=1)


def _create(provider):
    return AIFactory.create_speech_to_text(
        provider,
        "whisper-1",
        {"api_key": "test-key", "base_url": "https://stt.example.com/v1"},
    )


def _sent_format(provider, request):
    """Return the audio format sent by a provider that takes no file name."""
    if provider == "deepgram":
        return request.headers["content-type"]
    body = json.loads(request.content)
    if provider == "openrouter":
        return body["input_audio"]["format"]
    parts = body["contents"][0]["parts"]
    return next(part["inline_data"]["mime_type"] for part in parts if "inline_data" in part)


@pytest.fixture
def requests_sent():
    return []


@pytest.fixture
def transport(requests_sent):
    def handler(request: httpx.Request) -> httpx.Response:
        requests_sent.append(request)
        # One body that every provider can read its transcript from.
        return httpx.Response(
            200,
            json={
                "text": "hello",
                "results": {"channels": [{"alternatives": [{"transcript": "hello"}]}]},
                "candidates": [{"content": {"parts": [{"text": "hello"}]}}],
            },
        )

    return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def _azure_env(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://stt.example.com")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-06-01")


@pytest.mark.parametrize(
    "make_file", [_spooled_in_memory, _spooled_on_disk, tempfile.TemporaryFile]
)
@pytest.mark.parametrize("provider", _MULTIPART_PROVIDERS + _OTHER_PROVIDERS)
async def test_temporary_files_are_transcribed(provider, make_file, transport, requests_sent):
    model = _create(provider)
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)

    with make_file() as audio:
        audio.write(_AUDIO)
        audio.seek(0)
        assert model.transcribe(audio).text == "hello"
        audio.seek(0)
        assert (await model.atranscribe(audio)).text == "hello"

    assert len(requests_sent) == 2
    if provider in _MULTIPART_PROVIDERS:
        # Without a file name the part would be read as a plain text field.
        for request in requests_sent:
            assert b'name="file"; filename="audio.mp3"' in request.content
    else:
        for request in requests_sent:
            assert _sent_format(provider, request) == _DEFAULT_FORMATS[provider]


async def test_file_name_is_kept(transport, requests_sent):
    model = _create("openai")
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)
    audio = io.BytesIO(_AUDIO)
    audio.name = "meeting.wav"

    model.transcribe(audio)
    audio.seek(0)
    await model.atranscribe(audio)

    assert len(requests_sent) == 2
    for request in requests_sent:
        assert b'filename="meeting.wav"' in request.content
        assert b"audio/mpeg" not in request.content
