"""Gradium speech-to-text provider (REST ``POST /speech/asr``)."""

import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Union

from esperanto.common_types import (
    TranscriptionResponse,
    TranscriptionSegment,
    TranscriptionUsage,
)
from esperanto.providers.gradium_common import (
    api_error,
    arequest,
    default_base_url,
    request,
)
from esperanto.providers.stt.base import Model, SpeechToTextModel

DEFAULT_STT_MODEL = "default"
GRADIUM_STT_MODELS = (DEFAULT_STT_MODEL,)

AudioInput = Union[str, Path, BinaryIO]

# Gradium requires a language; "any" asks it to detect one.
_ANY_LANGUAGE = "any"
# Norwegian variants map to the code Gradium uses.
_LANGUAGE_ALIASES = {"nb": "no", "nn": "no"}
_LANGUAGE_CODE = re.compile(r"[a-z]{2}")

_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_OPUS_SAMPLE_RATE = 48000
_UNSUPPORTED_AUDIO = (
    "Gradium accepts PCM WAV or Ogg Opus audio only; convert other formats "
    "(MP3, M4A, ...) before transcribing"
)


def _normalize_language(language: Optional[str]) -> str:
    """ISO 639-1 code for Gradium: primary subtag of a BCP-47 tag, or "any"."""
    if not language:
        return _ANY_LANGUAGE
    primary = language.replace("_", "-").split("-")[0].lower()
    primary = _LANGUAGE_ALIASES.get(primary, primary)
    if not _LANGUAGE_CODE.fullmatch(primary):
        raise ValueError(
            f"Invalid language {language!r}: expected an ISO 639-1 code such as 'en'"
        )
    return primary


def _read(audio_file: AudioInput) -> bytes:
    if isinstance(audio_file, (str, Path)):
        return Path(audio_file).read_bytes()
    return audio_file.read()


def _u16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 2], "little")


def _u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "little")


def _wav_duration(data: bytes) -> float:
    """Seconds of audio in a PCM WAV file, from its fmt and data chunks."""
    offset, byte_rate = 12, 0
    while offset + 8 <= len(data):
        chunk_id, size, body = data[offset : offset + 4], _u32(data, offset + 4), offset + 8
        if chunk_id == b"fmt ":
            if size < 16:
                break
            tag = _u16(data, body)
            extensible_pcm = (
                tag == _WAVE_FORMAT_EXTENSIBLE
                and size >= 40
                and len(data) >= body + 40
                and _u16(data, body + 16) >= 22
                and data[body + 24 : body + 40]
                == bytes.fromhex("0100000000001000800000aa00389b71")
            )
            if tag != _WAVE_FORMAT_PCM and not extensible_pcm:
                raise ValueError(_UNSUPPORTED_AUDIO + " (this WAV is not PCM)")
            byte_rate = _u32(data, body + 8)
        elif chunk_id == b"data":
            if not byte_rate:
                break
            # Streamed WAVs leave the size unset (0 or 0xFFFFFFFF).
            available = len(data) - body
            return (size if 0 < size <= available else available) / byte_rate
        offset = body + size + (size & 1)  # chunks are padded to even sizes
    raise ValueError("Malformed WAV audio: no fmt chunk before the data chunk")


def _ogg_opus_duration(data: bytes) -> float:
    """Seconds of audio in an Ogg Opus file: the granule position (48 kHz
    samples) of the last page, minus the encoder pre-skip."""
    pre_skip = _u16(data, 38)  # OpusHead: magic(8) version(1) channels(1) pre_skip(2)
    offset, granule = 0, 0
    while offset + 27 <= len(data):
        if data[offset : offset + 4] != b"OggS":
            raise ValueError("Malformed Ogg Opus audio: bad page header")
        table_end = offset + 27 + data[offset + 26]
        page_granule = int.from_bytes(data[offset + 6 : offset + 14], "little", signed=True)
        if page_granule >= 0:  # -1: no packet ends on this page
            granule = page_granule
        offset = table_end + sum(data[offset + 27 : table_end])
    return max(granule - pre_skip, 0) / _OPUS_SAMPLE_RATE


@dataclass(frozen=True)
class _Audio:
    data: bytes
    content_type: str
    duration: float

    @classmethod
    def from_bytes(cls, data: bytes) -> "_Audio":
        """Identify the format from the content (names and suffixes lie),
        raising ValueError for anything Gradium cannot decode."""
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            return cls(data, "audio/wav", _wav_duration(data))
        if data[:4] == b"OggS" and data[28:36] == b"OpusHead":
            return cls(data, "audio/ogg", _ogg_opus_duration(data))
        raise ValueError(_UNSUPPORTED_AUDIO)


@dataclass(frozen=True)
class _AsrMessage:
    """One NDJSON line of a ``/speech/asr`` response."""

    type: str
    text: str = ""
    start_s: float = 0.0
    stop_s: Optional[float] = None
    message: str = ""

    @classmethod
    def from_dict(cls, data: object) -> "_AsrMessage":
        if not isinstance(data, dict) or not isinstance(data.get("type"), str):
            raise api_error("malformed response line")
        try:
            return cls(
                type=data["type"],
                text=str(data.get("text") or "").strip(),
                start_s=float(data.get("start_s") or 0.0),
                stop_s=None if data.get("stop_s") is None else float(data["stop_s"]),
                message=str(data.get("message") or "").strip(),
            )
        except (TypeError, ValueError) as e:
            raise api_error(f"malformed response line ({e})") from e


def _parse_messages(body: str) -> List[_AsrMessage]:
    messages = []
    # Every line must be a JSON object: a blank line is a malformed response.
    lines = body.split("\n") if body else []
    if lines and lines[-1] == "":
        lines.pop()
    for line in lines:
        try:
            messages.append(_AsrMessage.from_dict(json.loads(line)))
        except json.JSONDecodeError as e:
            raise api_error(f"malformed response line ({e})") from e
    return messages


@dataclass
class GradiumSpeechToTextModel(SpeechToTextModel):
    """Gradium speech-to-text provider.

    Sends PCM WAV or Ogg Opus audio to ``POST {base_url}/speech/asr`` and maps
    the NDJSON stream of ``text`` / ``end_text`` messages to a
    ``TranscriptionResponse``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()

        self.api_key = self.api_key or os.getenv("GRADIUM_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gradium API key not found. Set GRADIUM_API_KEY environment variable."
            )

        self.base_url = (self.base_url or default_base_url()).rstrip("/")

        self._create_http_clients()

    @property
    def provider(self) -> str:
        return "gradium"

    def _get_default_model(self) -> str:
        return DEFAULT_STT_MODEL

    def _get_models(self) -> List[Model]:
        return [Model(id=name, owned_by="gradium", context_window=None) for name in GRADIUM_STT_MODELS]

    def _request_kwargs(self, audio: _Audio, language: str) -> Dict[str, Any]:
        return {
            "headers": {"x-api-key": str(self.api_key), "Content-Type": audio.content_type},
            "content": audio.data,
            "params": {
                "model": self.get_model_name(),
                "json_config": json.dumps({"language": language}),
            },
        }

    def _build_response(
        self, body: str, audio: _Audio, language: str
    ) -> TranscriptionResponse:
        segments: List[TranscriptionSegment] = []
        for message in _parse_messages(body):
            if message.type == "text":
                if message.text:
                    segments.append(
                        TranscriptionSegment(
                            text=message.text, start=message.start_s, end=message.start_s
                        )
                    )
            elif message.type == "end_text":
                # Closes the previous text segment.
                if segments and message.stop_s is not None:
                    segments[-1] = segments[-1].model_copy(update={"end": message.stop_s})
            elif message.type == "error":
                raise api_error(message.message or "unknown error")
            # Other message types (e.g. VAD steps) carry no transcript.

        return TranscriptionResponse(
            text=" ".join(segment.text for segment in segments),
            language=None if language == _ANY_LANGUAGE else language,
            duration=audio.duration,
            # Gradium reports no usage. It bills STT per second of audio
            # transcribed (2 credits/s): https://docs.gradium.ai/guides/credits
            # and https://gradium.ai/pricing
            usage=TranscriptionUsage(input_seconds=audio.duration),
            model=self.get_model_name(),
            provider=self.provider,
            segments=segments or None,
        )

    def transcribe(
        self,
        audio_file: AudioInput,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> TranscriptionResponse:
        """Transcribe PCM WAV or Ogg Opus audio.

        ``prompt`` is not supported by Gradium and ignored.
        """
        lang = _normalize_language(language)
        audio = _Audio.from_bytes(_read(audio_file))
        response = request(
            self.client,
            "POST",
            f"{self.base_url}/speech/asr",
            **self._request_kwargs(audio, lang),
        )
        return self._build_response(response.text, audio, lang)

    async def atranscribe(
        self,
        audio_file: AudioInput,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> TranscriptionResponse:
        """Async version of :meth:`transcribe`."""
        lang = _normalize_language(language)
        # Inputs can be large recordings: read them off the event loop.
        audio = _Audio.from_bytes(await asyncio.to_thread(_read, audio_file))
        response = await arequest(
            self.async_client,
            "POST",
            f"{self.base_url}/speech/asr",
            **self._request_kwargs(audio, lang),
        )
        return self._build_response(response.text, audio, lang)
