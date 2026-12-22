"""Tests for the Gradium text-to-speech provider.

Single-voice speech is a REST call through real httpx clients on a mock
transport (the ``gradium_http`` fixture). Multi-speaker speech runs over the
Full-Duplex TTS WebSocket, so it is tested against a local fake server: real
handshake, headers and send/receive concurrency. Each fake session is a
coroutine scripting the server's side of one connection. Endpoint and HTTP
failure handling are covered in test_gradium_common.py.
"""

import asyncio
import base64
import json
import struct
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Tuple
from unittest.mock import patch

import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve

from esperanto.factory import AIFactory
from esperanto.providers.tts.gradium import (
    GradiumCapacityError,
    GradiumTextToSpeechModel,
)

pytestmark = pytest.mark.usefixtures("gradium_env")

Session = Callable[[ServerConnection, List[Dict[str, Any]]], Awaitable[None]]


@pytest.fixture
def model(gradium_http):
    gradium_http.reply(httpx.Response(200, content=b"RIFFaudio"))
    return gradium_http.install(GradiumTextToSpeechModel())


def test_discovery_lists_models_by_type():
    """Both modalities are discoverable, and model_type filters them."""
    tts = AIFactory.get_provider_models("gradium", model_type="text_to_speech")
    stt = AIFactory.get_provider_models("gradium", model_type="speech_to_text")
    assert [m.id for m in tts] == ["default", "full-duplex-tts"]
    assert [m.id for m in stt] == ["default"]


# -- single voice (REST) -----------------------------------------------------------


async def test_generate_speech(model, gradium_http, tmp_path):
    """The payload carries Gradium's settings (json_config as a JSON string,
    as the API expects), the audio is returned and saved, sync and async."""
    out = tmp_path / "out" / "hello.wav"
    result = model.generate_speech(
        "Hello.", "voice-a", output_file=out, json_config={"padding_bonus": -1}
    )

    sent = gradium_http.last
    assert str(sent.url) == "https://api.gradium.ai/api/speech/tts"
    assert sent.headers["x-api-key"] == "test-key"
    assert json.loads(sent.content) == {
        "text": "Hello.",
        "voice_id": "voice-a",
        "output_format": "wav",
        "model_name": "default",
        "only_audio": True,
        "json_config": '{"padding_bonus": -1}',
    }
    assert (result.audio_data, result.content_type) == (b"RIFFaudio", "audio/wav")
    assert out.read_bytes() == b"RIFFaudio"
    assert (await model.agenerate_speech("Hi", "voice-a")).audio_data == b"RIFFaudio"


def test_response_format_sets_the_format_and_content_type(model, gradium_http):
    """``response_format`` (the name other providers take) reaches Gradium and
    sets a matching content type; formats Gradium lacks fail before any
    request instead of silently returning WAV."""
    result = model.generate_speech("Hi", "v", response_format="opus")
    assert json.loads(gradium_http.last.content)["output_format"] == "opus"
    assert result.content_type == "audio/ogg"
    sent = len(gradium_http.requests)
    with pytest.raises(ValueError, match="response_format 'mp3'"):
        model.generate_speech("Hi", "v", response_format="mp3")
    assert len(gradium_http.requests) == sent


def test_output_format_is_an_alias(model, gradium_http):
    """Gradium's own ``output_format`` name works too, but must not contradict
    ``response_format``."""
    assert model.generate_speech("Hi", "v", output_format="pcm").content_type == "audio/pcm"
    with pytest.raises(ValueError, match="disagree"):
        model.generate_speech("Hi", "v", response_format="wav", output_format="opus")


@pytest.mark.parametrize(
    "kwargs", [{"response_format": ""}, {"response_format": "", "output_format": "opus"}]
)
def test_empty_response_format_is_rejected(model, gradium_http, kwargs):
    """An explicitly empty format is a caller bug: it must fail, not fall back
    to WAV or lose silently to the alias."""
    with pytest.raises(ValueError):
        model.generate_speech("Hi", "v", **kwargs)
    assert gradium_http.requests == []


def test_empty_audio_is_an_error(model, gradium_http):
    """A 200 without audio must not pass for (silent) speech."""
    gradium_http.reply(httpx.Response(200, content=b""))
    with pytest.raises(RuntimeError, match="no audio"):
        model.generate_speech("Hi", "v")


def test_available_voices_pages_through_the_catalog(model, gradium_http):
    """The catalog is larger than one page; every page is fetched and voice
    tags map to Esperanto genders."""
    page_size = 500
    first = [
        {"uid": f"v{i}", "name": f"Voice {i}", "language": "en", "tags": ["Feminine"]}
        for i in range(page_size)
    ]
    second = [{"uid": "last", "name": "Last", "language": "fr", "tags": ["Masculine"]}]
    gradium_http.reply(httpx.Response(200, json=first), httpx.Response(200, json=second))

    voices = model.available_voices

    assert len(voices) == page_size + 1
    assert voices["v0"].gender == "FEMALE"
    assert voices["last"].gender == "MALE"
    assert voices["last"].language_code == "fr"
    assert gradium_http.last.url.params["skip"] == str(page_size)


# -- multi-speaker (Full-Duplex TTS WebSocket) -------------------------------------


class FakeGradium:
    """Serves one scripted session per connection, in order."""

    def __init__(self, sessions: List[Session]):
        self.sessions = sessions
        self.received: List[List[Dict[str, Any]]] = []
        self.api_keys: List[str] = []

    async def handler(self, ws: ServerConnection) -> None:
        assert ws.request is not None
        self.api_keys.append(ws.request.headers.get("x-api-key", ""))
        log: List[Dict[str, Any]] = []
        self.received.append(log)
        await self.sessions[len(self.received) - 1](ws, log)


@asynccontextmanager
async def fake_gradium(*sessions: Session) -> AsyncIterator[Tuple[FakeGradium, str]]:
    fake = FakeGradium(list(sessions))
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        yield fake, f"http://127.0.0.1:{port}/api"


async def recv(ws: ServerConnection, log: List[Dict[str, Any]]) -> Dict[str, Any]:
    msg = json.loads(await ws.recv())
    log.append(msg)
    return msg


def ready(speakers: int = 3) -> str:
    names = [f"speaker_{i}" for i in range(speakers)]
    return json.dumps(
        {
            "type": "ready",
            "request_id": "req-1",
            "sample_rate": 48000,
            "text_stream_names": names,
            "audio_stream_names": ["tts"],
        }
    )


def frame(speaker_id: int) -> bytes:
    """A recognizable 4-byte PCM chunk per speaker."""
    return bytes([speaker_id + 1]) * 4


async def answer_lines(ws: ServerConnection, log: List[Dict[str, Any]]) -> None:
    """After `ready`: one audio frame and one word per line, then the end."""
    while (msg := await recv(ws, log))["type"] != "end_of_stream":
        speaker = msg["speaker_id"]
        await ws.send(json.dumps({"type": "audio", "stream_id": 0,
                                  "audio": base64.b64encode(frame(speaker)).decode()}))
        await ws.send(json.dumps({"type": "text", "text": "word", "stream_id": speaker}))
    await ws.send(json.dumps({"type": "end_of_stream"}))


async def conversation(ws: ServerConnection, log: List[Dict[str, Any]]) -> None:
    await recv(ws, log)  # setup
    await ws.send(ready())
    await answer_lines(ws, log)


def failing(message: str) -> Session:
    async def session(ws: ServerConnection, log: List[Dict[str, Any]]) -> None:
        await recv(ws, log)
        for _ in range(3):  # Gradium may repeat an error
            await ws.send(json.dumps({"type": "error", "message": message}))
        await ws.close(1011, message)

    return session


DIALOGUE = "Ada: Welcome back.\nBen: Glad to be here.\nAda: Let's start."
SPEAKERS = [{"speaker": "Ada", "voice": "voice-a"}, {"speaker": "Ben", "voice": "voice-b"}]
EXPECTED_PCM = frame(0) + frame(1) + frame(0)


def multi(base_url: str, sync: bool, **kwargs: Any):
    """Call the sync or async method; the sync one runs in a thread so the
    fake server keeps running on the event loop."""
    model = GradiumTextToSpeechModel(base_url=base_url)
    kwargs.setdefault("capacity_backoff", 0)
    if sync:
        return asyncio.to_thread(
            model.generate_multi_speaker_speech, DIALOGUE, SPEAKERS, **kwargs
        )
    return model.agenerate_multi_speaker_speech(DIALOGUE, SPEAKERS, **kwargs)


both = pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])


@both
async def test_dialogue_is_voiced_in_one_session(sync, tmp_path):
    """Lines reach Gradium in order with their speaker index, voices map to
    speakers in configuration order, and the mixed audio comes back as WAV."""
    out = tmp_path / "dialogue.wav"
    async with fake_gradium(conversation) as (fake, base_url):
        result = await multi(base_url, sync, output_file=out)

    setup, *texts, eos = fake.received[0]
    assert fake.api_keys == ["test-key"]
    assert setup["model_name"] == "full-duplex-tts"
    assert setup["voice_id"] == "voice-a"
    assert setup["additional_voice_ids"] == ["voice-b"]
    assert setup["output_format"] == "pcm"
    assert [(t["speaker_id"], t["text"]) for t in texts] == [
        (0, "Welcome back."), (1, "Glad to be here."), (0, "Let's start."),
    ]
    assert eos == {"type": "end_of_stream"}

    assert result.content_type == "audio/wav"
    assert result.audio_data[:4] == b"RIFF"
    assert struct.unpack("<I", result.audio_data[24:28])[0] == 48000  # sample rate
    assert result.audio_data[44:] == EXPECTED_PCM
    assert result.duration == len(EXPECTED_PCM) / 2 / 48000
    assert result.metadata == {"request_id": "req-1", "silent_speakers": []}
    assert out.read_bytes() == result.audio_data


@both
async def test_server_error_ends_the_session(sync):
    """The first error is the one reported, even if the server repeats it."""
    async with fake_gradium(failing("speaker_id 3 out of range")) as (_, base_url):
        with pytest.raises(RuntimeError) as exc_info:
            await multi(base_url, sync)
    assert str(exc_info.value) == "Gradium API error: speaker_id 3 out of range"


@both
async def test_capacity_rejection_is_retried(sync):
    """Capacity is small and transient: the session is retried, from scratch."""
    busy = failing("No worker currently available. Please try again.")
    async with fake_gradium(busy, conversation) as (fake, base_url):
        result = await multi(base_url, sync)
    assert len(fake.received) == 2
    assert result.audio_data[44:] == EXPECTED_PCM


@both
async def test_capacity_retries_are_bounded(sync):
    """A saturated service must release the caller, with a typed error they
    can retry later."""
    busy = failing("No worker currently available.")
    async with fake_gradium(busy, busy) as (fake, base_url):
        with pytest.raises(GradiumCapacityError):
            await multi(base_url, sync, capacity_retries=1)
    assert len(fake.received) == 2


@both
async def test_session_without_audio_is_an_error(sync):
    """A clean end without audio must not pass for an empty WAV."""
    async def mute(ws, log):
        await recv(ws, log)
        await ws.send(ready())
        while (await recv(ws, log))["type"] != "end_of_stream":
            pass
        await ws.send(json.dumps({"type": "end_of_stream"}))

    async with fake_gradium(mute) as (_, base_url):
        with pytest.raises(RuntimeError, match="no audio"):
            await multi(base_url, sync)


@both
async def test_model_with_too_few_speakers_is_refused(sync):
    """Extra voices would otherwise be dropped silently."""
    async def one_speaker(ws, log):
        await recv(ws, log)
        await ws.send(ready(speakers=1))
        await ws.wait_closed()

    async with fake_gradium(one_speaker) as (_, base_url):
        with pytest.raises(RuntimeError, match="serves 1 speaker"):
            await multi(base_url, sync)


@both
async def test_stuck_session_times_out(sync):
    """A server that goes quiet must not hang the caller forever."""
    async def silent(ws, log):
        await recv(ws, log)
        await ws.send(ready())
        await ws.wait_closed()

    async with fake_gradium(silent) as (_, base_url):
        with pytest.raises(RuntimeError, match="no message"):
            await multi(base_url, sync, idle_timeout=0.2)


@both
async def test_audio_beyond_the_cap_aborts(sync):
    """An endpoint that keeps streaming can't exhaust memory."""
    async with fake_gradium(conversation) as (_, base_url):
        with pytest.raises(RuntimeError, match="more than"):
            await multi(base_url, sync, max_audio_seconds=10 / 96000)


@both
async def test_silent_speaker_is_reported(sync):
    """The server doesn't flag a line routed to the wrong speaker; the word
    counts do, in metadata."""

    async def only_speaker_zero_words(ws, log):
        await recv(ws, log)
        await ws.send(ready())
        while (await recv(ws, log))["type"] != "end_of_stream":
            await ws.send(json.dumps({"type": "audio", "stream_id": 0,
                                      "audio": base64.b64encode(b"ab").decode()}))
            await ws.send(json.dumps({"type": "text", "text": "w", "stream_id": 0}))
        await ws.send(json.dumps({"type": "end_of_stream"}))

    async with fake_gradium(only_speaker_zero_words) as (_, base_url):
        result = await multi(base_url, sync)
    assert result.metadata["silent_speakers"] == [1]


@both
async def test_cross_origin_redirect_is_not_followed(sync):
    """A redirect would carry the x-api-key header to another host."""
    async with fake_gradium(conversation) as (other, other_url):
        port = other_url.split(":")[2].split("/")[0]

        def redirect(connection, request):
            response = connection.respond(HTTPStatus.FOUND, "")
            response.headers["Location"] = f"ws://localhost:{port}/api/speech/tts"
            return response

        async with serve(lambda ws: ws.wait_closed(), "127.0.0.1", 0,
                         process_request=redirect) as server:
            own_port = next(iter(server.sockets)).getsockname()[1]
            with pytest.raises(RuntimeError, match="Gradium API error"):
                await multi(f"http://127.0.0.1:{own_port}/api", sync)
    assert other.api_keys == []


@pytest.mark.parametrize(
    "text, error",
    [
        ("Ada: Hi\nCid: Hello", "Cid"),
        ("Ada: This sentence\ncontinues here.", "without a 'Speaker:' prefix"),
        ("Ada: Hi\n\nBen:   ", "Ben.*empty turn"),
        ("\n  \n", "No valid dialogue"),
    ],
    ids=["unknown speaker", "wrapped line", "empty turn", "no lines"],
)
def test_malformed_dialogue_is_rejected(text, error):
    """Dropping a line (unknown speaker, a turn wrapped onto a second line,
    a turn with no words) would silently change the conversation, so it
    fails before connecting."""
    model = GradiumTextToSpeechModel()
    with pytest.raises(ValueError, match=error):
        model.generate_multi_speaker_speech(text, SPEAKERS)


@pytest.mark.parametrize("count", [1, 4], ids=["one speaker", "four speakers"])
def test_speaker_count_outside_two_to_three_is_rejected(count):
    """Full-Duplex TTS takes two or three voices. With one, the server makes up
    a voice the caller never chose; with four, it refuses the session. Both
    fail before connecting."""
    speakers = [{"speaker": f"S{i}", "voice": f"voice-{i}"} for i in range(count)]
    model = GradiumTextToSpeechModel()
    with pytest.raises(ValueError, match="2 or 3 speakers"):
        model.generate_multi_speaker_speech("S0: Hi.", speakers)


def test_separate_output_streams_is_rejected():
    """The method returns one mixed WAV; with one track per speaker it would
    keep only speaker 0's, silently dropping the others."""
    model = GradiumTextToSpeechModel()
    with pytest.raises(ValueError, match="separate_output_streams"):
        model.generate_multi_speaker_speech(
            DIALOGUE, SPEAKERS, json_config={"separate_output_streams": True}
        )


@pytest.mark.parametrize(
    "kwargs",
    [{"capacity_retries": -1}, {"idle_timeout": 0}, {"max_audio_seconds": -5}],
)
def test_invalid_limits_are_rejected(kwargs):
    """Limits that would disable the timeouts or retries fail loudly."""
    model = GradiumTextToSpeechModel()
    with pytest.raises(ValueError):
        model.generate_multi_speaker_speech(DIALOGUE, SPEAKERS, **kwargs)


@both
async def test_proxy_settings_are_honoured(sync, monkeypatch):
    """A stub proxy observes CONNECT, proving the proxy is actually used."""
    requests = []

    async def proxy(reader, writer):
        requests.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(proxy, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{port}")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    async with server:
        with pytest.raises(RuntimeError, match="cannot connect"):
            await multi("https://gradium.invalid/api", sync)
    assert requests and requests[0].startswith(b"CONNECT gradium.invalid:443 ")


@both
@pytest.mark.parametrize("source", ["config", "env"])
async def test_configured_timeout_bounds_the_websocket_handshake(
    sync, source, monkeypatch
):
    """``timeout`` (config or ESPERANTO_TTS_TIMEOUT) applies to opening the
    dialogue session too, not only to REST calls: a server that accepts the
    connection but never answers the handshake releases the caller."""

    connections = []

    async def silent(reader, writer):
        connections.append(writer)  # hold the connection open, never answer

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    base_url = f"http://127.0.0.1:{port}/api"
    if source == "env":
        monkeypatch.setenv("ESPERANTO_TTS_TIMEOUT", "0.2")
        model = GradiumTextToSpeechModel(base_url=base_url)
    else:
        model = GradiumTextToSpeechModel(base_url=base_url, config={"timeout": 0.2})
    call = (
        asyncio.to_thread(model.generate_multi_speaker_speech, DIALOGUE, SPEAKERS)
        if sync
        else model.agenerate_multi_speaker_speech(DIALOGUE, SPEAKERS)
    )
    async with server:
        with pytest.raises(RuntimeError, match="connection timed out"):
            await asyncio.wait_for(call, timeout=5)
        assert connections, "the client never connected"
        for writer in connections:
            writer.close()


@both
async def test_session_past_the_deadline_aborts(sync):
    """Messages reset the idle timeout, so a chatty server needs an overall
    deadline to release the caller."""

    async def chatty(ws, log):
        await recv(ws, log)
        await ws.send(ready())
        while True:
            await ws.send(json.dumps({"type": "keepalive"}))
            await asyncio.sleep(0.01)

    with patch("esperanto.providers.tts.gradium._DEADLINE_MARGIN_S", 0.3):
        async with fake_gradium(chatty) as (_, base_url):
            with pytest.raises(RuntimeError, match="deadline"):
                await multi(base_url, sync, max_audio_seconds=0.01)


@both
async def test_capacity_close_right_after_setup_is_retried(sync):
    """Capacity can arrive as the close frame alone, before any message."""

    async def busy_close(ws, log):
        await recv(ws, log)
        await ws.close(1011, "No worker currently available.")

    async with fake_gradium(busy_close, conversation) as (fake, base_url):
        result = await multi(base_url, sync)
    assert len(fake.received) == 2
    assert result.audio_data[44:] == EXPECTED_PCM


async def test_instance_model_is_used_for_dialogue():
    """A model chosen at creation applies, unless it's the one-voice default."""
    async with fake_gradium(conversation, conversation) as (fake, base_url):
        custom = GradiumTextToSpeechModel(base_url=base_url, model_name="tts-ms-next")
        await custom.agenerate_multi_speaker_speech(DIALOGUE, SPEAKERS)
        default = GradiumTextToSpeechModel(base_url=base_url)
        await default.agenerate_multi_speaker_speech(DIALOGUE, SPEAKERS)
    assert fake.received[0][0]["model_name"] == "tts-ms-next"
    assert fake.received[1][0]["model_name"] == "full-duplex-tts"
