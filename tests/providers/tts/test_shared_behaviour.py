"""Behaviour every text-to-speech provider shares (#387)."""

import base64

import httpx
import pytest

from esperanto.factory import AIFactory
from esperanto.providers.tts.azure import AzureTextToSpeechModel
from esperanto.providers.tts.deepgram import DeepgramTextToSpeechModel
from esperanto.providers.tts.elevenlabs import ElevenLabsTextToSpeechModel
from esperanto.providers.tts.google import GoogleTextToSpeechModel
from esperanto.providers.tts.minimax import MiniMaxTextToSpeechModel
from esperanto.providers.tts.mistral import MistralTextToSpeechModel
from esperanto.providers.tts.openai import OpenAITextToSpeechModel
from esperanto.providers.tts.openai_compatible import OpenAICompatibleTextToSpeechModel
from esperanto.providers.tts.openrouter import OpenRouterTextToSpeechModel
from esperanto.providers.tts.vertex import VertexTextToSpeechModel
from esperanto.providers.tts.xai import XAITextToSpeechModel

pytestmark = pytest.mark.filterwarnings("ignore:OpenAI retires:FutureWarning")

AUDIO = b"RIFF\x00\x00\x00\x00WAVEaudio"
AUDIO_B64 = base64.b64encode(AUDIO).decode()

RAW = {"content": AUDIO}
GEMINI = {
    "json": {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"inlineData": {"mimeType": "audio/wav", "data": AUDIO_B64}}
                    ]
                }
            }
        ]
    }
}

# name -> (constructor, voice, wire response)
PROVIDERS = {
    "azure": (
        lambda: AzureTextToSpeechModel(
            api_key="k", base_url="https://r.example/openai/v1"
        ),
        "alloy",
        RAW,
    ),
    "deepgram": (lambda: DeepgramTextToSpeechModel(api_key="k"), "aura-2-thalia-en", RAW),
    "elevenlabs": (lambda: ElevenLabsTextToSpeechModel(api_key="k"), "Aria", RAW),
    "google": (lambda: GoogleTextToSpeechModel(api_key="k"), "Kore", GEMINI),
    "minimax": (
        lambda: MiniMaxTextToSpeechModel(api_key="k"),
        "English_expressive_narrator",
        {"json": {"data": {"audio": AUDIO.hex()}, "base_resp": {"status_code": 0}}},
    ),
    "mistral": (
        lambda: MistralTextToSpeechModel(api_key="k"),
        "en_paul_neutral",
        {"json": {"audio_data": AUDIO_B64}},
    ),
    "openai": (
        lambda: OpenAITextToSpeechModel(model_name="tts-1", api_key="k"),
        "alloy",
        RAW,
    ),
    "openai-realtime": (
        lambda: OpenAITextToSpeechModel(model_name="gpt-realtime-2.1-mini", api_key="k"),
        "marin",
        None,
    ),
    "openai-compatible": (
        lambda: OpenAICompatibleTextToSpeechModel(
            model_name="m", api_key="k", base_url="https://r.example/v1"
        ),
        "default",
        RAW,
    ),
    "openrouter": (
        lambda: OpenRouterTextToSpeechModel(api_key="k"),
        "en-US-AvaNeural",
        RAW,
    ),
    "vertex": (
        VertexTextToSpeechModel,
        "en-US-Standard-A",
        {"json": {"audioContent": AUDIO_B64}},
    ),
    "xai": (lambda: XAITextToSpeechModel(api_key="k"), "eve", RAW),
}


def test_every_registered_provider_is_covered():
    registered = set(AIFactory._provider_modules["text_to_speech"])
    assert registered - set(PROVIDERS) == set()


def _build_provider(provider_name, monkeypatch):
    """Build a model wired to a fake transport, its voice, and the requests it sent."""
    monkeypatch.setenv("VERTEX_PROJECT", "p")
    monkeypatch.setattr(VertexTextToSpeechModel, "_load_credentials", lambda self: None)
    monkeypatch.setattr(VertexTextToSpeechModel, "_get_access_token", lambda self: "t")

    build, voice, wire = PROVIDERS[provider_name]
    model = build()
    requests = []

    def handler(req):
        requests.append(req)
        return httpx.Response(200, **wire)

    if wire is None:  # Realtime: a WebSocket session instead of HTTP

        def session(text, voice, options=None):
            requests.append(f"{text} {voice}")
            return AUDIO

        async def asession(text, voice, options=None):
            return session(text, voice, options)

        monkeypatch.setattr(model, "_run_realtime_session", session)
        monkeypatch.setattr(model, "_arun_realtime_session", asession)
    else:
        model.client = httpx.Client(transport=httpx.MockTransport(handler))
        model.async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return model, voice, requests


@pytest.fixture(params=PROVIDERS)
def provider(request, monkeypatch):
    """A model wired to a fake transport, its voice, and the requests it sent."""
    return _build_provider(request.param, monkeypatch)


async def _generate(model, method, *args, **kwargs):
    if isinstance(model, OpenAITextToSpeechModel) and model.uses_realtime:
        kwargs["response_format"] = "pcm"  # mp3 needs an optional extra
    result = getattr(model, method)(*args, **kwargs)
    return await result if method.startswith("a") else result


@pytest.mark.parametrize("method", ["generate_speech", "agenerate_speech"])
async def test_empty_text_raises_value_error_before_any_request(provider, method):
    model, voice, requests = provider
    with pytest.raises(ValueError, match="Text must be a non-empty string"):
        await _generate(model, method, "", voice)
    assert requests == []


@pytest.mark.parametrize("method", ["generate_speech", "agenerate_speech"])
async def test_empty_voice_raises_value_error_before_any_request(provider, method):
    model, _, requests = provider
    with pytest.raises(ValueError, match="Voice must be a non-empty string"):
        await _generate(model, method, "Hello", "")
    assert requests == []


DEFAULT_VOICES = {
    "azure": "alloy",
    "deepgram": "aura-2-thalia-en",
    "minimax": "English_Graceful_Lady",
    "openai": "alloy",
    "openai-realtime": "alloy",
    "openai-compatible": "default",
    "openrouter": "en-US-AvaNeural",
    "xai": "eve",
}


@pytest.mark.parametrize("method", ["generate_speech", "agenerate_speech"])
@pytest.mark.parametrize("provider_name,expected_voice", list(DEFAULT_VOICES.items()))
@pytest.mark.parametrize("args", [(), (None,)], ids=["omitted", "none"])
async def test_voice_not_given_uses_the_default(
    request, monkeypatch, provider_name, expected_voice, method, args
):
    model, _, requests = _build_provider(provider_name, monkeypatch)
    await _generate(model, method, "Hello", *args)
    assert len(requests) == 1
    sent = (
        requests[0]
        if isinstance(requests[0], str)
        else f"{requests[0].url} {requests[0].content.decode()}"
    )
    assert expected_voice in sent


@pytest.mark.parametrize("method", ["generate_speech", "agenerate_speech"])
@pytest.mark.parametrize(
    "provider", ["elevenlabs", "google", "mistral", "vertex"], indirect=True
)
async def test_voice_none_raises_when_voice_is_required(provider, method):
    model, _, requests = provider
    with pytest.raises(ValueError, match="Voice must be a non-empty string"):
        await _generate(model, method, "Hello", None)
    assert requests == []


@pytest.mark.parametrize("method", ["generate_speech", "agenerate_speech"])
async def test_output_file_in_missing_directory_is_created(provider, method, tmp_path):
    model, voice, requests = provider
    output = tmp_path / "missing" / "dir" / "speech.bin"
    response = await _generate(model, method, "Hello", voice, output_file=output)
    assert len(requests) == 1
    assert response.audio_data == AUDIO
    assert output.read_bytes() == AUDIO


@pytest.mark.parametrize(
    "method", ["generate_multi_speaker_speech", "agenerate_multi_speaker_speech"]
)
@pytest.mark.parametrize("provider", ["google", "elevenlabs"], indirect=True)
async def test_multi_speaker_validates_and_saves(provider, method, tmp_path):
    model, voice, requests = provider
    speakers = [{"speaker": "Joe", "voice": voice}]
    with pytest.raises(ValueError, match="Text must be a non-empty string"):
        await _generate(model, method, "", speakers)
    with pytest.raises(ValueError, match="Text must be a non-empty string"):
        await _generate(model, method, "", [])
    with pytest.raises(ValueError, match="Voice must be a non-empty string"):
        await _generate(
            model, method, "Joe: Hello", [*speakers, {"speaker": "Jane", "voice": ""}]
        )
    assert requests == []

    output = tmp_path / "missing" / "speech.bin"
    await _generate(model, method, "Joe: Hello", speakers, output_file=output)
    assert output.read_bytes() == AUDIO


def test_star_import():
    namespace: dict = {}
    exec("from esperanto.providers.tts import *", namespace)
    assert "TextToSpeechModel" in namespace
