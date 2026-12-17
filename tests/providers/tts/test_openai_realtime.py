"""Tests for the OpenAI Realtime TTS provider (no network, no real ffmpeg)."""

import asyncio
import base64
import json
import ssl
import subprocess
import wave
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import pytest

from esperanto import AIFactory
from esperanto.common_types.tts import AudioResponse
from esperanto.providers.tts import openai_realtime
from esperanto.providers.tts.openai_realtime import OpenAIRealtimeTextToSpeechModel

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


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    """ffmpeg found, encoding mocked."""
    monkeypatch.setattr(openai_realtime, "_find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b"ID3mp3-bytes", b""))
    monkeypatch.setattr(openai_realtime.subprocess, "run", run)
    return run


@pytest.fixture
def no_ffmpeg(monkeypatch):
    monkeypatch.setattr(openai_realtime, "_find_ffmpeg", lambda: None)


@pytest.fixture
def model():
    return OpenAIRealtimeTextToSpeechModel(model_name=MODEL, api_key="test-key")


# --- Construction --------------------------------------------------------------


def test_init(model):
    assert model.model_name == MODEL
    assert model.provider == "openai-realtime"
    assert model.base_url == "https://api.openai.com/v1"


def test_factory_creates_provider():
    tts = AIFactory.create_text_to_speech(
        "openai-realtime", MODEL, config={"api_key": "test-key"}
    )
    assert isinstance(tts, OpenAIRealtimeTextToSpeechModel)
    assert tts.model_name == MODEL


@pytest.mark.parametrize("model_name", [None, ""])
def test_no_model_raises(model_name):
    with pytest.raises(ValueError, match="openai-realtime.*needs a model"):
        OpenAIRealtimeTextToSpeechModel(model_name=model_name, api_key="test-key")


def test_factory_without_model_raises():
    with pytest.raises(ValueError, match="needs a model"):
        AIFactory.create_text_to_speech("openai-realtime", config={"api_key": "k"})


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    assert OpenAIRealtimeTextToSpeechModel(model_name=MODEL).api_key == "env-key"


def test_missing_api_key_raises():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIRealtimeTextToSpeechModel(model_name=MODEL)


def test_missing_extra_names_it(monkeypatch):
    monkeypatch.setattr(openai_realtime, "_sync_connect", None)
    monkeypatch.setattr(openai_realtime, "_async_connect", None)
    with pytest.raises(ImportError, match=r"esperanto\[realtime\]"):
        OpenAIRealtimeTextToSpeechModel(model_name=MODEL, api_key="test-key")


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


def test_models_lists_realtime_only(model):
    response = Mock(status_code=200)
    response.json.return_value = {
        "data": [{"id": MODEL}, {"id": "tts-1"}, {"id": "gpt-realtime-2.1"}]
    }
    model.client = Mock(get=Mock(return_value=response))
    assert [m.id for m in model._get_models()] == [MODEL, "gpt-realtime-2.1"]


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
    assert response.provider == "openai-realtime"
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


def test_generate_speech_mp3_uses_ffmpeg(model, sync_ws, fake_ffmpeg):
    sync_ws()
    response = model.generate_speech("Hi")  # mp3 is the default, as for `openai`

    assert response.audio_data == b"ID3mp3-bytes"
    assert response.content_type == "audio/mp3"
    command = fake_ffmpeg.call_args[0][0]
    assert command[0] == "/usr/bin/ffmpeg"
    assert command[command.index("-f") + 1] == "s16le"
    assert command[-3:] == ["-f", "mp3", "pipe:1"]
    assert fake_ffmpeg.call_args[1]["input"] == PCM


def test_output_file(model, sync_ws, tmp_path):
    sync_ws()
    target = tmp_path / "out" / "speech.pcm"
    model.generate_speech("Hi", output_file=target, response_format="pcm")
    assert target.read_bytes() == PCM


async def test_agenerate_speech_wav(model, async_ws):
    fake = async_ws()
    response = await model.agenerate_speech("Hi", voice="alloy", response_format="wav")
    assert fake.calls[0][0].startswith("wss://api.openai.com/v1/realtime?model=")
    assert [e["type"] for e in fake.socket.sent][-1] == "response.create"
    assert response.content_type == "audio/wav"
    assert fake.socket.closed


async def test_agenerate_speech_mp3_uses_async_ffmpeg(model, async_ws, monkeypatch):
    async_ws()
    monkeypatch.setattr(openai_realtime, "_find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    process = Mock(returncode=0)
    process.communicate = AsyncMock(return_value=(b"ID3async", b""))
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(openai_realtime.asyncio, "create_subprocess_exec", spawn)

    response = await model.agenerate_speech("Hi")

    assert response.audio_data == b"ID3async"
    process.communicate.assert_awaited_once_with(PCM)
    command = list(spawn.await_args[0])
    assert command[0] == "/usr/bin/ffmpeg"
    assert command[command.index("-f") + 1] == "s16le"
    assert command[-3:] == ["-f", "mp3", "pipe:1"]


# --- Errors ------------------------------------------------------------------------


def test_missing_ffmpeg_raises_before_connecting(model, sync_ws, no_ffmpeg):
    fake = sync_ws()
    with pytest.raises(RuntimeError, match="needs ffmpeg"):
        model.generate_speech("Hi")
    assert fake.calls == []


async def test_missing_ffmpeg_raises_async(model, async_ws, no_ffmpeg):
    fake = async_ws()
    with pytest.raises(RuntimeError, match="needs ffmpeg"):
        await model.agenerate_speech("Hi")
    assert fake.calls == []


def test_wav_does_not_need_ffmpeg(model, sync_ws, no_ffmpeg):
    sync_ws()
    assert model.generate_speech("Hi", response_format="wav").content_type == "audio/wav"


def test_ffmpeg_failure_is_reported(model, sync_ws, fake_ffmpeg):
    sync_ws()
    fake_ffmpeg.return_value = subprocess.CompletedProcess([], 1, b"", b"Unknown encoder")
    with pytest.raises(RuntimeError, match="Unknown encoder"):
        model.generate_speech("Hi")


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
    with pytest.raises(RuntimeError, match="connection refused"):
        model.generate_speech("Hi", response_format="pcm")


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


# --- Finding ffmpeg -------------------------------------------------------------


def test_find_ffmpeg_prefers_imageio_ffmpeg(monkeypatch):
    fake = Mock(get_ffmpeg_exe=Mock(return_value="/bundled/ffmpeg"))
    monkeypatch.setattr(openai_realtime, "_imageio_ffmpeg", fake)
    monkeypatch.setattr(openai_realtime.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert openai_realtime._find_ffmpeg() == "/bundled/ffmpeg"


def test_find_ffmpeg_falls_back_to_path(monkeypatch):
    fake = Mock(get_ffmpeg_exe=Mock(side_effect=RuntimeError("none")))
    monkeypatch.setattr(openai_realtime, "_imageio_ffmpeg", fake)
    monkeypatch.setattr(openai_realtime.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert openai_realtime._find_ffmpeg() == "/usr/bin/ffmpeg"


def test_find_ffmpeg_without_imageio_ffmpeg(monkeypatch):
    monkeypatch.setattr(openai_realtime, "_imageio_ffmpeg", None)
    monkeypatch.setattr(openai_realtime.shutil, "which", lambda name: None)
    assert openai_realtime._find_ffmpeg() is None


def test_missing_ffmpeg_message_names_the_extra(model, sync_ws, no_ffmpeg):
    sync_ws()
    with pytest.raises(RuntimeError, match=r"esperanto\[realtime\]"):
        model.generate_speech("Hi")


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
    tts = OpenAIRealtimeTextToSpeechModel(
        model_name=MODEL, api_key="k", base_url="http://localhost:8080/v1/"
    )
    tts.generate_speech("Hi", response_format="pcm")
    url, kwargs = fake.calls[0]
    assert url == f"ws://localhost:8080/v1/realtime?model={MODEL}"
    assert "ssl" not in kwargs


def test_timeout_from_config(sync_ws):
    fake = sync_ws()
    tts = OpenAIRealtimeTextToSpeechModel(model_name=MODEL, api_key="k", timeout=42)
    tts.generate_speech("Hi", response_format="pcm")
    assert fake.calls[0][1]["open_timeout"] == 42


def test_sync_timeout_without_response_done(sync_ws, monkeypatch):
    sync_ws(audio_events()[:-1])  # no response.done
    clock = iter([0.0, 0.0, 100.0])
    monkeypatch.setattr(openai_realtime.time, "monotonic", lambda: next(clock))
    tts = OpenAIRealtimeTextToSpeechModel(model_name=MODEL, api_key="k", timeout=1)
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
    tts = OpenAIRealtimeTextToSpeechModel(model_name=MODEL, api_key="k", timeout=0.05)
    with pytest.raises(RuntimeError, match="No complete response from OpenAI Realtime"):
        await tts.agenerate_speech("Hi", response_format="pcm")
    assert fake.socket.closed


def test_ssl_verification_disabled_is_honoured(sync_ws):
    fake = sync_ws()
    with pytest.warns(UserWarning, match="SSL verification is disabled"):
        tts = OpenAIRealtimeTextToSpeechModel(
            model_name=MODEL, api_key="k", verify_ssl=False
        )
        tts.generate_speech("Hi", response_format="pcm")
    context = fake.calls[0][1]["ssl"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_NONE
