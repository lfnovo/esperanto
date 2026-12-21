"""Tests for the Gradium speech-to-text provider.

Requests go through real httpx clients on a mock transport (the
``gradium_http`` fixture), so the URL, headers and body are the ones sent.
Endpoint and HTTP failure handling are covered in test_gradium_common.py.
"""

import io
import json
import struct
from pathlib import Path

import httpx
import pytest

from esperanto.factory import AIFactory
from esperanto.providers.stt.gradium import GradiumSpeechToTextModel

NDJSON = "\n".join(
    json.dumps(m)
    for m in [
        {"type": "text", "text": "Hello world", "start_s": 0.5, "stream_id": 0},
        {"type": "end_text", "stop_s": 1.4, "stream_id": 0},
        {"type": "step", "vad": []},
        {"type": "text", "text": "again.", "start_s": 1.6, "stream_id": 0},
        {"type": "end_text", "stop_s": 2.0, "stream_id": 0},
    ]
)


def pcm_wav(seconds: float = 0.5, format_tag: int = 1, rate: int = 24000) -> bytes:
    """Mono 16-bit WAV, with a LIST chunk before the data as many tools write."""
    samples = b"\x00\x00" * int(seconds * rate)
    fmt = struct.pack("<HHIIHH", format_tag, 1, rate, rate * 2, 2, 16)
    chunks = (
        b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"LIST" + struct.pack("<I", 3) + b"abc\x00"  # odd size: padded
        + b"data" + struct.pack("<I", len(samples)) + samples
    )
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def ogg_page(payload: bytes, granule: int) -> bytes:
    return (
        b"OggS\x00\x00" + struct.pack("<q", granule) + b"\x00" * 12
        + bytes([1, len(payload)]) + payload
    )


def ogg_opus(seconds: float, pre_skip: int = 312) -> bytes:
    head = b"OpusHead\x01\x01" + struct.pack("<HIhB", pre_skip, 48000, 0, 0)
    return (
        ogg_page(head, 0)
        + ogg_page(b"audio", -1)  # no packet ends here
        + ogg_page(b"audio", int(seconds * 48000) + pre_skip)
    )


@pytest.fixture
def model(gradium_http):
    gradium_http.reply(httpx.Response(200, text=NDJSON))
    return gradium_http.install(GradiumSpeechToTextModel())


def sent_config(gradium_http) -> dict:
    return json.loads(gradium_http.last.url.params["json_config"])


def test_factory_creates_gradium_stt(gradium_env):
    """The provider is reachable by name and defaults to Gradium's model."""
    model = AIFactory.create_speech_to_text("gradium")
    assert isinstance(model, GradiumSpeechToTextModel)
    assert model.get_model_name() == "default"


@pytest.mark.parametrize("as_path", [str, Path, "file"], ids=["str", "Path", "file"])
async def test_request_and_response(model, gradium_http, tmp_path, as_path):
    """Audio goes as the raw body with its Content-Type; the NDJSON stream
    becomes text plus segments whose end comes from the next end_text.
    Paths (str or Path) and file objects are all accepted, sync and async."""
    wav = tmp_path / "speech.wav"
    wav.write_bytes(pcm_wav())
    source = io.BytesIO(wav.read_bytes()) if as_path == "file" else as_path(wav)

    result = model.transcribe(source, language="fr-CA")

    sent = gradium_http.last
    assert str(sent.url).startswith("https://api.gradium.ai/api/speech/asr?")
    assert sent.headers["x-api-key"] == "test-key"
    assert sent.headers["content-type"] == "audio/wav"
    assert sent.content == pcm_wav()
    assert sent.url.params["model"] == "default"
    assert sent_config(gradium_http) == {"language": "fr"}  # ISO 639-1
    assert result.text == "Hello world again."
    assert result.language == "fr"
    assert [(s.text, s.start, s.end) for s in result.segments] == [
        ("Hello world", 0.5, 1.4),
        ("again.", 1.6, 2.0),
    ]

    if as_path == "file":
        source.seek(0)
    assert (await model.atranscribe(source, language="fr")).text == result.text


@pytest.mark.parametrize(
    "audio, content_type, seconds",
    [(pcm_wav(1.5), "audio/wav", 1.5), (ogg_opus(2.25), "audio/ogg", 2.25)],
    ids=["wav", "opus"],
)
def test_duration_and_usage_come_from_the_audio(model, gradium_http, audio, content_type, seconds):
    """Gradium reports neither duration nor usage but bills per second of
    audio, so both are computed from what was sent."""
    result = model.transcribe(io.BytesIO(audio))
    assert gradium_http.last.headers["content-type"] == content_type
    assert result.duration == pytest.approx(seconds)
    assert result.usage.input_seconds == pytest.approx(seconds)


@pytest.mark.parametrize(
    "audio",
    [b"ID3\x04 mp3 frames", pcm_wav(format_tag=7), b"OggS" + b"\x00" * 24 + b"vorbis"],
    ids=["mp3", "mu-law wav", "ogg vorbis"],
)
def test_unsupported_audio_fails_before_any_request(model, gradium_http, audio):
    """Gradium decodes PCM WAV and Ogg Opus only: anything else is a clear
    local error rather than a paid round trip ending in a 500."""
    with pytest.raises(ValueError, match="PCM WAV or Ogg Opus"):
        model.transcribe(io.BytesIO(audio))
    assert gradium_http.requests == []


def test_language_is_required_so_unknown_means_any(model, gradium_http):
    """Gradium rejects requests without a language, and does not say what it
    detected: callers without one still work, and get no invented language."""
    result = model.transcribe(io.BytesIO(pcm_wav()))
    assert sent_config(gradium_http) == {"language": "any"}
    assert result.language is None


@pytest.mark.parametrize("language", ["en ", " en", "english", "eng", "e1"])
def test_malformed_language_is_rejected(model, gradium_http, language):
    """Stray whitespace or a language name is a caller bug: say so locally
    rather than guessing a code."""
    with pytest.raises(ValueError, match="Invalid language"):
        model.transcribe(io.BytesIO(pcm_wav()), language=language)
    assert gradium_http.requests == []


@pytest.mark.parametrize(
    "body, error",
    [
        (json.dumps({"type": "error", "message": "pipeline failed"}), "pipeline failed"),
        ("[1, 2]", "malformed response line"),
        ("{not json", "malformed response line"),
        (" ", "malformed response line"),
        ("", "malformed response line"),
    ],
    ids=["error line", "not an object", "not json", "whitespace line", "blank line"],
)
def test_bad_stream_raises(model, gradium_http, body, error):
    """An error line or garbage (blank lines included) in a 200 stream must
    not pass for a (partial) transcript. The final newline ending an NDJSON
    body is not a line."""
    gradium_http.reply(httpx.Response(200, text=f"{NDJSON}\n{body}\n{NDJSON}\n"))
    with pytest.raises(RuntimeError, match=f"Gradium API error: {error}"):
        model.transcribe(io.BytesIO(pcm_wav()))


def test_silence_gives_empty_text(model, gradium_http):
    """No speech is a valid result, with no segments rather than empty ones."""
    gradium_http.reply(httpx.Response(200, text=""))
    result = model.transcribe(io.BytesIO(pcm_wav()))
    assert result.text == ""
    assert result.segments is None


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_unicode_line_separators_in_transcript(model, gradium_http, separator):
    gradium_http.reply(httpx.Response(200, text=json.dumps({"type": "text", "text": "a" + separator + "b"}, ensure_ascii=False) + "\n"))
    assert model.transcribe(io.BytesIO(pcm_wav())).text == "a" + separator + "b"


@pytest.mark.parametrize("language", ["nb", "nn"])
def test_language_alias_and_ignored_prompt(model, gradium_http, language):
    model.transcribe(io.BytesIO(pcm_wav()), language=language, prompt="ignored")
    assert sent_config(gradium_http) == {"language": "no"}


@pytest.mark.parametrize("size", [0, 0xFFFFFFFF])
def test_streamed_wav_size(model, size):
    wav = pcm_wav()
    offset = wav.index(b"data") + 4
    wav = wav[:offset] + struct.pack("<I", size) + wav[offset + 4:]
    assert model.transcribe(io.BytesIO(wav)).duration == pytest.approx(0.5)


@pytest.mark.parametrize("subformat,valid", [(1, True), (3, False), (7, False)])
def test_extensible_wav_subformat(model, gradium_http, subformat, valid):
    wav = pcm_wav()
    fmt = bytearray(wav[20:36])
    fmt[:2] = struct.pack("<H", 0xFFFE)
    fmt += struct.pack("<HHI", 22, 16, 0) + struct.pack("<I", subformat) + bytes.fromhex("00001000800000aa00389b71")
    wav = wav[:16] + struct.pack("<I", len(fmt)) + fmt + wav[36:]
    if valid:
        assert model.transcribe(io.BytesIO(wav)).duration == pytest.approx(0.5)
    else:
        with pytest.raises(ValueError, match="not PCM"):
            model.transcribe(io.BytesIO(wav))
        assert not gradium_http.requests
