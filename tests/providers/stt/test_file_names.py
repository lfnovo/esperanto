"""The file name sent for a path or a named file object."""

import io
import json
import re
from pathlib import Path

import httpx
import pytest

from esperanto import AIFactory
from esperanto.providers.stt.base import _audio_filename

_MULTIPART_PROVIDERS = ["openai", "groq", "azure", "mistral", "elevenlabs", "openai-compatible"]
_OTHER_PROVIDERS = ["deepgram", "google", "openrouter"]


@pytest.fixture(autouse=True)
def _azure_env(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://stt.example.com")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-06-01")


def _create(provider, handler):
    model = AIFactory.create_speech_to_text(
        provider,
        "whisper-1",
        {"api_key": "test-key", "base_url": "https://stt.example.com/v1"},
    )
    model.client = httpx.Client(transport=httpx.MockTransport(handler))
    model.async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return model


async def _transcribe(provider, path, as_file_object):
    """Transcribe ``path`` sync and async, and return the two requests sent."""
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        # One body that every provider can read its transcript from.
        return httpx.Response(
            200,
            json={
                "text": "hello",
                "results": {"channels": [{"alternatives": [{"transcript": "hello"}]}]},
                "candidates": [{"content": {"parts": [{"text": "hello"}]}}],
            },
        )

    model = _create(provider, handler)

    if as_file_object:
        with open(path, "rb") as audio:
            model.transcribe(audio)
            audio.seek(0)
            await model.atranscribe(audio)
    else:
        model.transcribe(str(path))
        await model.atranscribe(str(path))

    assert len(requests) == 2
    return requests


def _sent_file(request):
    """Return the file name and content type of the multipart file part."""
    match = re.search(
        rb'name="file"; filename="([^"]*)"\r\nContent-Type: ([^\r]*)', request.content
    )
    assert match, request.content
    return match[1].decode(), match[2].decode()


@pytest.mark.parametrize("as_file_object", [False, True])
@pytest.mark.parametrize("provider", _MULTIPART_PROVIDERS)
async def test_only_the_base_name_is_sent(provider, as_file_object, tmp_path):
    path = tmp_path / "meeting.flac"
    path.write_bytes(b"mock audio")

    for request in await _transcribe(provider, path, as_file_object):
        name, content_type = _sent_file(request)
        assert name == "meeting.flac"
        assert "flac" in content_type
        assert tmp_path.name.encode() not in request.content


@pytest.mark.parametrize("as_file_object", [False, True])
@pytest.mark.parametrize("provider", _MULTIPART_PROVIDERS + _OTHER_PROVIDERS)
async def test_name_without_extension_is_treated_as_mp3(provider, as_file_object, tmp_path):
    path = tmp_path / "tmpe1ubmx3r"
    path.write_bytes(b"mock audio")

    for request in await _transcribe(provider, path, as_file_object):
        if provider in _MULTIPART_PROVIDERS:
            assert _sent_file(request) == ("audio.mp3", "audio/mpeg")
        elif provider == "deepgram":
            assert request.headers["content-type"] == "audio/mpeg"
        elif provider == "google":
            parts = json.loads(request.content)["contents"][0]["parts"]
            assert [p["inline_data"]["mime_type"] for p in parts if "inline_data" in p] == [
                "audio/mp3"
            ]
        else:
            assert json.loads(request.content)["input_audio"]["format"] == "mp3"


@pytest.mark.parametrize("as_file_object", [False, True])
async def test_google_still_rejects_an_unsupported_extension(as_file_object, tmp_path):
    path = tmp_path / "notes.txt"
    path.write_bytes(b"not audio")

    model = _create("google", lambda request: pytest.fail("a request was sent"))
    audio = io.BytesIO(b"not audio")
    audio.name = str(path)
    source = audio if as_file_object else str(path)

    with pytest.raises(ValueError, match="Unsupported audio format: .txt"):
        model.transcribe(source)
    audio.seek(0)
    with pytest.raises(ValueError, match="Unsupported audio format: .txt"):
        await model.atranscribe(source)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("/home/me/x.wav", "x.wav"),
        (b"/home/me/x.wav", "x.wav"),
        (Path("/home/me/x.wav"), "x.wav"),
        ("x.wav", "x.wav"),
        ("/home/me.dir/x", "default.mp3"),
        ("/home/me/.wav", "default.mp3"),
        ("/home/me/", "default.mp3"),
        ("", "default.mp3"),
        (None, "default.mp3"),
        (0, "default.mp3"),
        (False, "default.mp3"),
    ],
)
def test_audio_filename(name, expected):
    audio = io.BytesIO()
    audio.name = name
    assert _audio_filename(audio, "default.mp3") == expected
    if isinstance(name, str):
        assert _audio_filename(name, "default.mp3") == expected
