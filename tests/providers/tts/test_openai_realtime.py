"""Tests for Realtime models under the `openai` TTS provider (no network)."""

import asyncio
import base64
import json
import ssl
import struct
import warnings
import wave
from io import BytesIO
from unittest.mock import Mock

import pytest
from websockets.asyncio.server import serve

from esperanto import AIFactory
from esperanto.common_types.tts import AudioResponse
from esperanto.providers.tts import openai_realtime
from esperanto.providers.tts.openai import OpenAITextToSpeechModel

MODEL = "gpt-realtime-2.1-mini"
PCM = b"\x01\x00\x02\x00" * 1200  # 2400 samples = 0.1 s at 24 kHz


def audio_events(pcm=PCM, delta_type="response.output_audio.delta"):
    half = len(pcm) // 2
    return [
        {"type": "session.created"},
        {"type": "session.updated"},
        {"type": delta_type, "delta": base64.b64encode(pcm[:half]).decode()},
        {"type": delta_type, "delta": base64.b64encode(pcm[half:]).decode()},
        {"type": "response.output_audio.done"},
        {"type": "response.done", "response": {"status": "completed"}},
    ]


class FakeSyncWebSocket:
    def __init__(self, events):
        self.events = [json.dumps(e) for e in events]
        self.sent = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def send(self, message):
        self.sent.append(json.loads(message))

    def recv(self, timeout=None):
        assert timeout is not None and timeout > 0
        return self.events.pop(0)


class FakeAsyncWebSocket(FakeSyncWebSocket):
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        return False

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def recv(self):
        return self.events.pop(0)


class FakeConnect:
    """Stands in for websockets' connect(); records how it was called."""

    def __init__(self, socket):
        self.socket = socket
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.socket


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ESPERANTO_SSL_VERIFY", raising=False)
    monkeypatch.delenv("ESPERANTO_SSL_CA_BUNDLE", raising=False)


@pytest.fixture
def sync_ws(monkeypatch):
    def install(events=None):
        fake = FakeConnect(FakeSyncWebSocket(audio_events() if events is None else events))
        monkeypatch.setattr(openai_realtime, "_sync_connect", fake)
        return fake

    return install


@pytest.fixture
def async_ws(monkeypatch):
    def install(events=None):
        fake = FakeConnect(FakeAsyncWebSocket(audio_events() if events is None else events))
        monkeypatch.setattr(openai_realtime, "_async_connect", fake)
        return fake

    return install


class FakeEncoder:
    """Stands in for lameenc.Encoder; records its settings and input."""

    instances: list = []

    def __init__(self):
        self.settings = {}
        self.encoded = b""
        FakeEncoder.instances.append(self)

    def set_in_sample_rate(self, rate):
        self.settings["rate"] = rate

    def set_channels(self, channels):
        self.settings["channels"] = channels

    def set_bit_rate(self, kbps):
        self.settings["bit_rate"] = kbps

    def set_quality(self, quality):
        self.settings["quality"] = quality

    def encode(self, pcm):
        self.encoded += pcm
        return bytearray(b"ID3mp3")

    def flush(self):
        return bytearray(b"-bytes")


@pytest.fixture
def fake_lameenc(monkeypatch):
    """MP3 extra installed, encoding faked."""
    FakeEncoder.instances = []
    monkeypatch.setattr(openai_realtime, "_lameenc", Mock(Encoder=FakeEncoder))
    return FakeEncoder


@pytest.fixture
def no_lameenc(monkeypatch):
    monkeypatch.setattr(openai_realtime, "_lameenc", None)


@pytest.fixture
def model():
    return OpenAITextToSpeechModel(model_name=MODEL, api_key="test-key")


# --- Construction --------------------------------------------------------------


def test_init(model):
    assert model.model_name == MODEL
    assert model.provider == "openai"
    assert model.uses_realtime
    assert model.base_url == "https://api.openai.com/v1"


def test_factory_routes_realtime_model_under_openai():
    tts = AIFactory.create_text_to_speech("openai", MODEL, config={"api_key": "test-key"})
    assert isinstance(tts, OpenAITextToSpeechModel)
    assert tts.uses_realtime


def test_openai_realtime_is_not_a_provider_name():
    assert "openai-realtime" not in AIFactory.get_available_providers()["text_to_speech"]


@pytest.mark.parametrize(
    "model_name, realtime",
    [
        (MODEL, True),
        ("gpt-realtime", True),
        ("gpt-4o-realtime-preview", True),
        ("tts-1", False),
        ("tts-1-hd", False),
        ("gpt-4o-mini-tts", False),
        (None, False),
    ],
)
def test_is_realtime_model(model_name, realtime):
    assert openai_realtime.is_realtime_model(model_name) is realtime


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    assert OpenAITextToSpeechModel(model_name=MODEL).api_key == "env-key"


def test_realtime_call_emits_no_retirement_warning(model, sync_ws):
    sync_ws()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.generate_speech("Hi", response_format="pcm")
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]


def test_no_hard_coded_voice_list(model):
    """Esperanto keeps no Realtime voice list (#356); the name goes to OpenAI."""
    assert model.available_voices == {}


def test_any_voice_name_is_sent_as_given(model, sync_ws):
    fake = sync_ws()
    model.generate_speech("Hi", voice="some-new-voice", response_format="pcm")
    assert fake.socket.sent[0]["session"]["audio"]["output"]["voice"] == "some-new-voice"


def test_unknown_voice_surfaces_openai_error(model, sync_ws):
    sync_ws(
        [
            {
                "type": "error",
                "error": {"message": "Invalid value: 'nova'. Supported values are: ..."},
            }
        ]
    )
    with pytest.raises(RuntimeError, match="Invalid value: 'nova'"):
        model.generate_speech("Hi", voice="nova", response_format="pcm")


def test_models_lists_tts_and_realtime_models(model):
    response = Mock(status_code=200)
    response.json.return_value = {
        "data": [{"id": MODEL}, {"id": "tts-1"}, {"id": "gpt-4o"}, {"id": "gpt-realtime-2.1"}]
    }
    model.client = Mock(get=Mock(return_value=response))
    assert [m.id for m in model._get_models()] == [MODEL, "tts-1", "gpt-realtime-2.1"]


# --- Session flow ----------------------------------------------------------------


def test_generate_speech_wav_session_flow(model, sync_ws):
    fake = sync_ws()
    response = model.generate_speech("Olá, tudo bem?", voice="marin", response_format="wav")

    url, kwargs = fake.calls[0]
    assert url == f"wss://api.openai.com/v1/realtime?model={MODEL}"
    assert kwargs["additional_headers"] == {"Authorization": "Bearer test-key"}
    assert kwargs["open_timeout"] == 300.0
    assert "ssl" not in kwargs

    sent = fake.socket.sent
    assert [e["type"] for e in sent] == [
        "session.update",
        "conversation.item.create",
        "response.create",
    ]
    session = sent[0]["session"]
    assert session["output_modalities"] == ["audio"]
    assert "word for word" in session["instructions"]
    assert session["audio"]["output"]["voice"] == "marin"
    assert session["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert sent[1]["item"]["content"] == [{"type": "input_text", "text": "Olá, tudo bem?"}]
    assert fake.socket.closed

    assert isinstance(response, AudioResponse)
    assert response.content_type == "audio/wav"
    assert response.provider == "openai"
    assert response.model == MODEL
    assert response.voice == "marin"
    assert response.duration == pytest.approx(0.1)
    with wave.open(BytesIO(response.audio_data)) as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.readframes(wav_file.getnframes()) == PCM


def test_generate_speech_pcm(model, sync_ws):
    sync_ws()
    response = model.generate_speech("Hi", voice="alloy", response_format="pcm")
    assert response.audio_data == PCM
    assert response.content_type == "audio/pcm"


def test_beta_audio_delta_name_accepted(model, sync_ws):
    sync_ws(audio_events(delta_type="response.audio.delta"))
    assert model.generate_speech("Hi", response_format="pcm").audio_data == PCM


def test_generate_speech_mp3_uses_lameenc(model, sync_ws, fake_lameenc):
    sync_ws()
    response = model.generate_speech("Hi")  # mp3 is the default, as for /audio/speech

    assert response.audio_data == b"ID3mp3-bytes"
    assert response.content_type == "audio/mp3"
    (encoder,) = fake_lameenc.instances
    assert encoder.settings["rate"] == 24000
    assert encoder.settings["channels"] == 1
    assert encoder.settings["bit_rate"] == openai_realtime.MP3_BITRATE_KBPS
    assert encoder.encoded == PCM


def test_real_lameenc_produces_mp3_frames(model, sync_ws):
    pytest.importorskip("lameenc")
    tone = b"".join(struct.pack("<h", (i * 97) % 8000 - 4000) for i in range(24000))
    sync_ws(audio_events(pcm=tone))
    audio = model.generate_speech("Hi").audio_data
    assert audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0  # MPEG frame sync


def test_output_file(model, sync_ws, tmp_path):
    sync_ws()
    target = tmp_path / "out" / "speech.pcm"
    model.generate_speech("Hi", output_file=target, response_format="pcm")
    assert target.read_bytes() == PCM


async def test_agenerate_speech_output_file(model, async_ws, tmp_path):
    async_ws()
    target = tmp_path / "out" / "speech.wav"
    response = await model.agenerate_speech("Hi", output_file=target, response_format="wav")
    assert target.read_bytes() == response.audio_data


async def test_agenerate_speech_wav(model, async_ws):
    fake = async_ws()
    response = await model.agenerate_speech("Hi", voice="alloy", response_format="wav")
    assert fake.calls[0][0].startswith("wss://api.openai.com/v1/realtime?model=")
    assert [e["type"] for e in fake.socket.sent][-1] == "response.create"
    assert response.content_type == "audio/wav"
    assert fake.socket.closed


async def test_agenerate_speech_mp3_uses_lameenc(model, async_ws, fake_lameenc):
    async_ws()
    response = await model.agenerate_speech("Hi")
    assert response.audio_data == b"ID3mp3-bytes"
    assert response.content_type == "audio/mp3"
    assert fake_lameenc.instances[0].encoded == PCM


# --- Errors ------------------------------------------------------------------------


def test_missing_mp3_extra_raises_before_connecting(model, sync_ws, no_lameenc):
    fake = sync_ws()
    with pytest.raises(ImportError, match=r'esperanto\[mp3\].*"wav" or\s+"pcm"'):
        model.generate_speech("Hi")
    assert fake.calls == []


async def test_missing_mp3_extra_raises_async(model, async_ws, no_lameenc):
    fake = async_ws()
    with pytest.raises(ImportError, match=r"esperanto\[mp3\]"):
        await model.agenerate_speech("Hi")
    assert fake.calls == []


@pytest.mark.parametrize("response_format", ["wav", "pcm"])
def test_wav_and_pcm_need_no_extra(model, sync_ws, no_lameenc, response_format):
    sync_ws()
    response = model.generate_speech("Hi", response_format=response_format)
    assert response.content_type == f"audio/{response_format}"


def test_server_error_event(model, sync_ws):
    sync_ws(
        [
            {"type": "session.created"},
            {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid voice 'nova'"}},
        ]
    )
    with pytest.raises(RuntimeError, match="Invalid voice 'nova'"):
        model.generate_speech("Hi", voice="nova", response_format="pcm")


async def test_server_error_event_async(model, async_ws):
    async_ws([{"type": "error", "error": {"message": "Model not found"}}])
    with pytest.raises(RuntimeError, match="Model not found"):
        await model.agenerate_speech("Hi", response_format="pcm")


def test_failed_response_status(model, sync_ws):
    sync_ws(
        [
            {
                "type": "response.done",
                "response": {"status": "failed", "status_details": {"reason": "server_error"}},
            }
        ]
    )
    with pytest.raises(RuntimeError, match="failed.*server_error"):
        model.generate_speech("Hi", response_format="pcm")


def test_no_audio_is_an_error(model, sync_ws):
    sync_ws([{"type": "response.done", "response": {"status": "completed"}}])
    with pytest.raises(RuntimeError, match="no audio"):
        model.generate_speech("Hi", response_format="pcm")


def test_connection_error_wrapped(model, monkeypatch):
    def refuse(url, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(openai_realtime, "_sync_connect", refuse)
    with pytest.raises(RuntimeError, match="connection refused") as exc:
        model.generate_speech("Hi", response_format="pcm")
    assert not hasattr(exc.value, "status_code")


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_refused_handshake_has_the_status_code(status):
    """A real server on localhost refuses the WebSocket with an HTTP status."""

    async def refuse(connection, request):
        return connection.respond(status, "Refused")

    async with serve(lambda ws: None, "127.0.0.1", 0, process_request=refuse) as server:
        port = server.sockets[0].getsockname()[1]
        model = OpenAITextToSpeechModel(
            model_name=MODEL, api_key="test-key", base_url=f"http://127.0.0.1:{port}/v1"
        )
        with pytest.raises(RuntimeError) as async_error:
            await model.agenerate_speech("Hi", response_format="pcm")
        with pytest.raises(RuntimeError) as sync_error:
            await asyncio.to_thread(model.generate_speech, "Hi", response_format="pcm")

    for error in (sync_error.value, async_error.value):
        assert type(error) is RuntimeError
        assert str(error) == (
            "Failed to generate speech: "
            f"server rejected WebSocket connection: HTTP {status}"
        )
        assert error.status_code == status


async def test_wrong_key_event_has_no_status_code(model, sync_ws, async_ws):
    """What OpenAI does with a wrong key: it accepts the connection, then says so."""
    event = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "code": "invalid_api_key",
            "message": "Incorrect API key provided",
        },
    }
    sync_ws([event])
    async_ws([event])
    with pytest.raises(RuntimeError, match="Incorrect API key") as sync_error:
        model.generate_speech("Hi", response_format="pcm")
    with pytest.raises(RuntimeError, match="Incorrect API key") as async_error:
        await model.agenerate_speech("Hi", response_format="pcm")
    assert not hasattr(sync_error.value, "status_code")
    assert not hasattr(async_error.value, "status_code")


def test_unsupported_parameter_raises(model, sync_ws):
    fake = sync_ws()
    with pytest.raises(ValueError, match="stream_format"):
        model.generate_speech("Hi", response_format="pcm", stream_format="sse")
    assert fake.calls == []


# --- Voice style: /audio/speech parameters mapped onto the session -------------


def test_speed_is_mapped_to_session(model, sync_ws):
    fake = sync_ws()
    model.generate_speech("Hi", response_format="pcm", speed=1.25)
    assert fake.socket.sent[0]["session"]["audio"]["output"]["speed"] == 1.25


def test_no_speed_leaves_session_default(model, sync_ws):
    fake = sync_ws()
    model.generate_speech("Hi", response_format="pcm")
    assert "speed" not in fake.socket.sent[0]["session"]["audio"]["output"]


@pytest.mark.parametrize("speed", [0.1, 1.6, 4.0, "fast", True])
def test_speed_out_of_range_raises_before_connecting(model, sync_ws, speed):
    fake = sync_ws()
    with pytest.raises(ValueError, match="speed from 0.25 to 1.5"):
        model.generate_speech("Hi", response_format="pcm", speed=speed)
    assert fake.calls == []


def test_instructions_are_added_to_verbatim_instructions(model, sync_ws):
    fake = sync_ws()
    model.generate_speech(
        "Hi", response_format="pcm", instructions="Calm, warm, slow pace."
    )
    sent = fake.socket.sent[0]["session"]["instructions"]
    assert sent.startswith(openai_realtime.VERBATIM_INSTRUCTIONS)
    assert sent.endswith("Calm, warm, slow pace.")
    # The text itself still goes as the user message, not as instructions.
    assert fake.socket.sent[1]["item"]["content"][0]["text"] == "Hi"


async def test_speed_and_instructions_async(model, async_ws):
    fake = async_ws()
    await model.agenerate_speech(
        "Hi", response_format="pcm", speed=0.8, instructions="Cheerful."
    )
    session = fake.socket.sent[0]["session"]
    assert session["audio"]["output"]["speed"] == 0.8
    assert session["instructions"].endswith("Cheerful.")


@pytest.mark.parametrize("instructions", ["", "   ", 42])
def test_invalid_instructions_raise(model, sync_ws, instructions):
    sync_ws()
    with pytest.raises(ValueError, match="instructions"):
        model.generate_speech("Hi", response_format="pcm", instructions=instructions)


# --- Formats ----------------------------------------------------------------


def test_unsupported_format_raises(model, sync_ws):
    sync_ws()
    with pytest.raises(ValueError, match="Supported: mp3, wav, pcm"):
        model.generate_speech("Hi", response_format="opus")


@pytest.mark.parametrize("response_format", [[], {}, None, 3])
def test_non_string_format_raises_value_error(model, sync_ws, response_format):
    sync_ws()
    with pytest.raises(ValueError, match="Unsupported response_format"):
        model.generate_speech("Hi", response_format=response_format)


def test_empty_text_raises(model, sync_ws):
    sync_ws()
    with pytest.raises(ValueError, match="Text"):
        model.generate_speech("", response_format="pcm")


# --- Connection settings -----------------------------------------------------------


def test_custom_base_url_maps_to_websocket(sync_ws):
    fake = sync_ws()
    tts = OpenAITextToSpeechModel(
        model_name=MODEL, api_key="k", base_url="http://localhost:8080/v1/"
    )
    tts.generate_speech("Hi", response_format="pcm")
    url, kwargs = fake.calls[0]
    assert url == f"ws://localhost:8080/v1/realtime?model={MODEL}"
    assert "ssl" not in kwargs


def test_timeout_from_config(sync_ws):
    fake = sync_ws()
    tts = OpenAITextToSpeechModel(model_name=MODEL, api_key="k", timeout=42)
    tts.generate_speech("Hi", response_format="pcm")
    assert fake.calls[0][1]["open_timeout"] == 42


def test_sync_timeout_without_response_done(sync_ws, monkeypatch):
    sync_ws(audio_events()[:-1])  # no response.done
    clock = iter([0.0, 0.0, 100.0])
    monkeypatch.setattr(openai_realtime.time, "monotonic", lambda: next(clock))
    tts = OpenAITextToSpeechModel(model_name=MODEL, api_key="k", timeout=1)
    with pytest.raises(RuntimeError, match="No complete response from OpenAI Realtime"):
        tts.generate_speech("Hi", response_format="pcm")


class HangingAsyncWebSocket(FakeAsyncWebSocket):
    """Sends its events, then never answers again."""

    async def recv(self):
        if self.events:
            return self.events.pop(0)
        await asyncio.Event().wait()


async def test_async_timeout_without_response_done(monkeypatch):
    fake = FakeConnect(HangingAsyncWebSocket(audio_events()[:-1]))
    monkeypatch.setattr(openai_realtime, "_async_connect", fake)
    tts = OpenAITextToSpeechModel(model_name=MODEL, api_key="k", timeout=0.05)
    with pytest.raises(RuntimeError, match="No complete response from OpenAI Realtime"):
        await tts.agenerate_speech("Hi", response_format="pcm")
    assert fake.socket.closed


def test_ssl_verification_disabled_is_honoured(sync_ws):
    fake = sync_ws()
    with pytest.warns(UserWarning, match="SSL verification is disabled"):
        tts = OpenAITextToSpeechModel(
            model_name=MODEL, api_key="k", verify_ssl=False
        )
        tts.generate_speech("Hi", response_format="pcm")
    context = fake.calls[0][1]["ssl"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_NONE
