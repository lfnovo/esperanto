"""Gradium text-to-speech provider.

- ``generate_speech``: one voice, REST ``POST {base_url}/speech/tts``.
- ``generate_multi_speaker_speech``: a dialogue voiced by Gradium's
  Full-Duplex TTS model over the TTS WebSocket. Two or three voices are
  generated together in one session, each speaker hearing the others. Same
  call shape as ElevenLabs' text-to-dialogue.
"""

import asyncio
import base64
import concurrent.futures
import json
import os
import ssl
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from esperanto.common_types import Model
from esperanto.common_types.tts import AudioResponse, Voice
from esperanto.providers.gradium_common import arequest, default_base_url, request
from esperanto.providers.tts.base import TextToSpeechModel

DEFAULT_TTS_MODEL = "default"
DEFAULT_FULL_DUPLEX_MODEL = "full-duplex-tts"
GRADIUM_TTS_MODELS = (DEFAULT_TTS_MODEL, DEFAULT_FULL_DUPLEX_MODEL)

_OUTPUT_CONTENT_TYPES = {"wav": "audio/wav", "pcm": "audio/pcm", "opus": "audio/ogg"}

# Full-Duplex session limits (overridable per call through kwargs).
# One audio message is 80 ms, so a healthy session is never quiet for long.
_DEFAULT_IDLE_TIMEOUT_S = 120.0
# Longest Full-Duplex session Gradium's published plans allow (L plan: 60
# minutes; the server ends the session at the plan's limit). Audio is held in
# memory: 2 bytes per sample at 48 kHz, about 345 MB per hour.
_DEFAULT_MAX_AUDIO_S = 3600.0
# Wall-clock allowance on top of the audio length (waiting for a worker,
# generation slower than real time).
_DEADLINE_MARGIN_S = 900.0
_MAX_MESSAGE_BYTES = 4 * 1024 * 1024
_CAPACITY_ERROR = "No worker currently available"
# A Full-Duplex conversation has two or three speakers. The server accepts a
# single voice but then makes up the second one, so that is refused here.
_MIN_SPEAKERS, _MAX_SPEAKERS = 2, 3


class GradiumCapacityError(RuntimeError):
    """No Gradium worker was free to take the session. Retryable."""


@dataclass(frozen=True)
class _DialogueLine:
    speaker_id: int
    text: str


@dataclass(frozen=True)
class _Limits:
    idle_timeout: float
    max_audio_seconds: float
    capacity_retries: int
    capacity_backoff: float

    @property
    def deadline(self) -> float:
        return self.max_audio_seconds + _DEADLINE_MARGIN_S


def _api_error(message: str, request_id: Optional[str]) -> RuntimeError:
    error_cls = (
        GradiumCapacityError if message.startswith(_CAPACITY_ERROR) else RuntimeError
    )
    suffix = f" (request_id: {request_id})" if request_id else ""
    return error_cls(f"Gradium API error: {message}{suffix}")


def _wav(pcm: Union[bytes, bytearray], sample_rate: int) -> bytes:
    """Wrap s16le mono PCM in a WAV header, copying the samples once."""
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
    header += b"fmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16
    )
    return header + b"data" + struct.pack("<I", len(pcm)) + pcm


def _parse_dialogue(
    text: str, speaker_configs: List[Dict[str, str]]
) -> Tuple[List[str], List[_DialogueLine]]:
    """Voices in speaker order and the ``Speaker: text`` turns.

    Blank lines are skipped; an empty turn (``Ada:``) is an error.
    """
    if not _MIN_SPEAKERS <= len(speaker_configs) <= _MAX_SPEAKERS:
        raise ValueError(
            f"speaker_configs must name {_MIN_SPEAKERS} or {_MAX_SPEAKERS} "
            f"speakers, got {len(speaker_configs)}"
        )
    index: Dict[str, int] = {}
    voices: List[str] = []
    for config in speaker_configs:
        speaker, voice = config.get("speaker"), config.get("voice")
        if not speaker or not voice:
            raise ValueError("Each speaker config needs 'speaker' and 'voice'")
        if speaker in index:
            raise ValueError(f"Speaker '{speaker}' is configured twice")
        index[speaker] = len(voices)
        voices.append(voice)

    lines: List[_DialogueLine] = []
    for raw in text.strip().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        # Dropping a line would silently change the conversation, so lines
        # without a known speaker (a turn wrapped onto a second line, a typo)
        # and turns without words are errors.
        if ":" not in raw:
            raise ValueError(f"Dialogue line without a 'Speaker:' prefix: {raw[:60]!r}")
        speaker, dialogue = (part.strip() for part in raw.split(":", 1))
        if speaker not in index:
            raise ValueError(f"Speaker '{speaker}' has no entry in speaker_configs")
        if not dialogue:
            raise ValueError(f"Speaker '{speaker}' has an empty turn: {raw[:60]!r}")
        lines.append(_DialogueLine(index[speaker], dialogue))
    if not lines:
        raise ValueError(
            "No valid dialogue found. Text should contain speaker names "
            "followed by ':' and their dialogue."
        )
    return voices, lines


class _FullDuplexSession:
    """Protocol state for one Full-Duplex session.

    Feed it every server message with ``handle``; it returns True once the
    session is complete and raises RuntimeError on failure.
    """

    def __init__(self, voice_count: int, max_audio_seconds: float):
        self.voice_count = voice_count
        self.max_audio_seconds = max_audio_seconds
        self.request_id: Optional[str] = None
        self.sample_rate = 48000
        self.ready = False
        self.pcm = bytearray()
        self.words: Counter = Counter()
        self._max_bytes: Optional[int] = None

    def handle(self, raw: Union[str, bytes]) -> bool:
        if isinstance(raw, bytes):
            return False  # The protocol is JSON text.
        try:
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                return False
            kind = msg.get("type")
            if kind == "ready":
                speakers = msg.get("text_stream_names") or []
                self.request_id = msg.get("request_id")
                if len(speakers) < self.voice_count:
                    raise _api_error(
                        f"the model serves {len(speakers)} speaker(s), "
                        f"{self.voice_count} voices were given",
                        self.request_id,
                    )
                self.sample_rate = int(msg.get("sample_rate") or 48000)
                self._max_bytes = int(self.max_audio_seconds * self.sample_rate * 2)
                self.ready = True
            elif kind == "audio":
                # Mixed output: one stream with every voice in it.
                if not self.ready or msg.get("stream_id", 0) != 0:
                    return False
                chunk = base64.b64decode(msg["audio"], validate=True)
                if (
                    self._max_bytes is not None
                    and len(self.pcm) + len(chunk) > self._max_bytes
                ):
                    raise _api_error(
                        f"more than {self.max_audio_seconds:.0f}s of audio",
                        self.request_id,
                    )
                self.pcm += chunk
            elif kind == "text":
                # Word timings; vocal bursts come back as "[laughter]"-style words.
                try:
                    stream = int(msg.get("stream_id") or 0)
                except (TypeError, ValueError):
                    return False
                if not str(msg.get("text") or "").startswith("["):
                    self.words[stream] += 1
            elif kind == "error":
                raise _api_error(
                    str(msg.get("message") or "").strip() or "unknown error",
                    self.request_id,
                )
            elif kind == "cancelled":
                raise _api_error("session cancelled", self.request_id)
            elif kind == "end_of_stream":
                if not self.ready:
                    raise _api_error("session ended before it was ready", None)
                if not self.pcm:
                    raise _api_error("no audio returned", self.request_id)
                return True
            # Unknown message types are ignored: the protocol may grow.
            return False
        except (KeyError, TypeError, ValueError) as e:  # includes JSON and base64
            raise _api_error(f"malformed message ({e})", self.request_id) from e

    def closed(self, code: Optional[int], reason: Optional[str]) -> RuntimeError:
        """Error for a connection closed before end_of_stream."""
        reason = (reason or "").strip()
        if reason.startswith(_CAPACITY_ERROR):
            # Capacity can be signalled by the close frame alone.
            return _api_error(reason, self.request_id)
        detail = (
            f" (close code {code}{': ' + reason if reason else ''})" if code else ""
        )
        return _api_error(f"session closed before it finished{detail}", self.request_id)

    def silent_speakers(self, lines: Sequence[_DialogueLine]) -> List[int]:
        return sorted({line.speaker_id for line in lines} - set(self.words))


@dataclass
class GradiumTextToSpeechModel(TextToSpeechModel):
    """Gradium text-to-speech provider."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.api_key = self.api_key or os.getenv("GRADIUM_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gradium API key not found. Set GRADIUM_API_KEY environment variable."
            )

        self.base_url = (self.base_url or default_base_url()).rstrip("/")
        self.model_name = self.model_name or self._get_default_model()

        self._create_http_clients()

    @property
    def provider(self) -> str:
        return "gradium"

    def _get_default_model(self) -> str:
        return DEFAULT_TTS_MODEL

    def _get_models(self) -> List[Model]:
        return [
            Model(id=name, owned_by="gradium", context_window=None)
            for name in GRADIUM_TTS_MODELS
        ]

    def _headers(self) -> Dict[str, str]:
        return {"x-api-key": str(self.api_key)}

    # -- voices -------------------------------------------------------------

    @property
    def available_voices(self) -> Dict[str, Voice]:
        """Catalog and custom voices, keyed by voice id."""
        voices: Dict[str, Voice] = {}
        page = 500
        for skip in range(0, 50 * page, page):
            response = request(
                self.client,
                "GET",
                f"{self.base_url}/voices/",
                headers=self._headers(),
                params={"include_catalog": "true", "limit": page, "skip": skip},
            )
            items = response.json()
            for item in items:
                tags = {str(tag).lower() for tag in item.get("tags") or []}
                gender = (
                    "MALE"
                    if "masculine" in tags
                    else "FEMALE"
                    if "feminine" in tags
                    else "NEUTRAL"
                )
                voices[item["uid"]] = Voice(
                    name=item.get("name") or item["uid"],
                    id=item["uid"],
                    gender=gender,
                    language_code=item.get("language"),
                    description=item.get("description"),
                )
            if len(items) < page:
                break
        return voices

    # -- one voice (REST) -----------------------------------------------------

    def _speech_payload(
        self, text: str, voice: str, kwargs: Dict[str, Any]
    ) -> Dict[str, Any]:
        self.validate_parameters(text, voice, self.model_name)
        # ``response_format`` is the name other providers use; ``output_format``
        # is Gradium's own. Either works; both must agree. A value given
        # explicitly is validated even when falsy ("" is not "use the default").
        response_format = kwargs.get("response_format")
        output_format = kwargs.get("output_format")
        if (
            response_format is not None
            and output_format is not None
            and response_format != output_format
        ):
            raise ValueError(
                f"response_format {response_format!r} and output_format "
                f"{output_format!r} disagree; pass only one"
            )
        if response_format is not None:
            output_format = response_format
        elif output_format is None:
            output_format = "wav"
        if output_format not in _OUTPUT_CONTENT_TYPES:
            raise ValueError(
                f"Unsupported response_format {output_format!r}; "
                f"use one of {sorted(_OUTPUT_CONTENT_TYPES)}"
            )
        payload: Dict[str, Any] = {
            "text": text,
            "voice_id": voice,
            "output_format": output_format,
            "model_name": self.model_name,
            "only_audio": True,
        }
        if kwargs.get("json_config"):
            payload["json_config"] = json.dumps(kwargs["json_config"])
        return payload

    def _speech_response(
        self,
        response: httpx.Response,
        payload: Dict[str, Any],
        output_file: Optional[Union[str, Path]],
    ) -> AudioResponse:
        audio = response.content
        if not audio:
            raise RuntimeError("Gradium API error: no audio returned")
        if output_file:
            self.save_audio(audio, output_file)
        return AudioResponse(
            audio_data=audio,
            content_type=_OUTPUT_CONTENT_TYPES[payload["output_format"]],
            model=payload["model_name"],
            voice=payload["voice_id"],
            provider=self.provider,
        )

    def generate_speech(
        self,
        text: str,
        voice: str,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> AudioResponse:
        """Generate speech in one voice.

        Kwargs: ``response_format`` (``wav`` default, ``pcm``, ``opus``;
        ``output_format`` is accepted as an alias) and ``json_config`` (dict of Gradium voice settings, e.g. ``padding_bonus``).
        """
        payload = self._speech_payload(text, voice, kwargs)
        response = request(
            self.client,
            "POST",
            f"{self.base_url}/speech/tts",
            headers=self._headers(),
            json=payload,
        )
        return self._speech_response(response, payload, output_file)

    async def agenerate_speech(
        self,
        text: str,
        voice: str,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> AudioResponse:
        """Async version of :meth:`generate_speech`."""
        payload = self._speech_payload(text, voice, kwargs)
        response = await arequest(
            self.async_client,
            "POST",
            f"{self.base_url}/speech/tts",
            headers=self._headers(),
            json=payload,
        )
        return self._speech_response(response, payload, output_file)

    # -- dialogue (Full-Duplex TTS, WebSocket) --------------------------------

    def _websocket_url(self) -> str:
        parts = urlsplit(str(self.base_url))
        scheme = {"https": "wss", "http": "ws"}.get(parts.scheme, parts.scheme)
        if scheme not in ("wss", "ws") or not parts.hostname:
            raise ValueError(f"Invalid Gradium base URL: {self.base_url!r}")
        return f"{scheme}://{parts.netloc}{parts.path.rstrip('/')}/speech/tts"

    def _ssl_context(self, url: str) -> Optional[ssl.SSLContext]:
        if not url.startswith("wss://"):
            return None
        verify = self._get_ssl_verify()
        if verify is True:
            return None  # system trust store
        if isinstance(verify, str):
            return ssl.create_default_context(cafile=verify)
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context

    def _dialogue_model(self, kwargs: Dict[str, Any]) -> str:
        """Explicit ``model_name`` kwarg, else the instance's model unless it
        is the one-voice default, else Full-Duplex TTS."""
        if kwargs.get("model_name"):
            return str(kwargs["model_name"])
        if self.model_name and self.model_name != DEFAULT_TTS_MODEL:
            return self.model_name
        return DEFAULT_FULL_DUPLEX_MODEL

    @staticmethod
    def _limits(kwargs: Dict[str, Any]) -> _Limits:
        limits = _Limits(
            idle_timeout=float(kwargs.get("idle_timeout", _DEFAULT_IDLE_TIMEOUT_S)),
            max_audio_seconds=float(
                kwargs.get("max_audio_seconds", _DEFAULT_MAX_AUDIO_S)
            ),
            capacity_retries=int(kwargs.get("capacity_retries", 2)),
            capacity_backoff=float(kwargs.get("capacity_backoff", 10.0)),
        )
        if limits.idle_timeout <= 0 or limits.max_audio_seconds <= 0:
            raise ValueError("idle_timeout and max_audio_seconds must be positive")
        if limits.capacity_retries < 0 or limits.capacity_backoff < 0:
            raise ValueError("capacity_retries and capacity_backoff must be >= 0")
        return limits

    def generate_multi_speaker_speech(
        self,
        text: str,
        speaker_configs: List[Dict[str, str]],
        output_file: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> AudioResponse:
        """Voice a dialogue with Gradium's Full-Duplex TTS model, as WAV.

        Args:
            text: One ``Speaker: line`` per line, in conversation order.
                Gradium script markup (``[emotion]``, ``word[[reaction]]``,
                ``**emphasis**``) is passed through; escape brackets in text
                you don't control, since malformed markup fails the session.
            speaker_configs: ``[{"speaker": ..., "voice": ...}]``; two or
                three speakers. The first is speaker 0.
            output_file: Optional path to save the audio.
            **kwargs: ``model_name`` (default: the instance's model, or
                ``full-duplex-tts`` for the one-voice default), ``json_config``
                (dict: ``turn_gap``, ``padding_bonus``, ...), ``idle_timeout``,
                ``max_audio_seconds``, ``capacity_retries``,
                ``capacity_backoff``.
        """
        # One implementation: run the async one on a private event loop in a
        # worker thread, which works whether or not the caller has a loop.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                self.agenerate_multi_speaker_speech(
                    text, speaker_configs, output_file, **kwargs
                ),
            ).result()

    async def agenerate_multi_speaker_speech(
        self,
        text: str,
        speaker_configs: List[Dict[str, str]],
        output_file: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> AudioResponse:
        """Async version of :meth:`generate_multi_speaker_speech`."""
        voices, lines = _parse_dialogue(text, speaker_configs)
        limits = self._limits(kwargs)
        model_name = self._dialogue_model(kwargs)
        setup: Dict[str, Any] = {
            "type": "setup",
            "model_name": model_name,
            "voice_id": voices[0],
            "additional_voice_ids": voices[1:],
            "output_format": "pcm",
            # Without a log level the server sends no warnings at all.
            "log_level": "warning",
        }
        json_config = kwargs.get("json_config")
        if json_config:
            if json_config.get("separate_output_streams"):
                # One track per speaker would leave only speaker 0's track in
                # the single mixed WAV this method returns.
                raise ValueError(
                    "separate_output_streams is not supported: "
                    "generate_multi_speaker_speech returns one mixed track"
                )
            setup["json_config"] = json_config

        url = self._websocket_url()
        connect_kwargs: Dict[str, Any] = {
            "additional_headers": self._headers(),
            "max_size": _MAX_MESSAGE_BYTES,
            # Same budget as the REST calls (timeout= / ESPERANTO_TTS_TIMEOUT).
            "open_timeout": self._get_timeout(),
        }
        context = self._ssl_context(url)
        if context is not None:
            connect_kwargs["ssl"] = context

        class _connect_without_redirects(connect):
            # A redirect would carry the x-api-key header to whatever host it
            # names: never follow one (proxies are still honoured).
            def process_redirect(self, exc: Exception) -> Exception:
                return exc

        for attempt in range(limits.capacity_retries + 1):
            session = _FullDuplexSession(len(voices), limits.max_audio_seconds)
            try:
                await asyncio.wait_for(
                    self._run_session(
                        _connect_without_redirects(url, **connect_kwargs),
                        setup,
                        lines,
                        session,
                        limits,
                    ),
                    timeout=limits.deadline,
                )
            except GradiumCapacityError:
                if attempt == limits.capacity_retries:
                    raise
                await asyncio.sleep(limits.capacity_backoff * (attempt + 1))
                continue
            except asyncio.TimeoutError:
                raise _api_error(
                    f"session ran past its {limits.deadline:.0f}s deadline",
                    session.request_id,
                ) from None
            except (OSError, InvalidHandshake) as e:
                # Network, TLS, open timeout, handshake rejection (a refused
                # redirect included).
                raise RuntimeError(
                    f"Gradium API error: cannot connect to {url}: {e}"
                ) from e
            return self._dialogue_response(session, lines, model_name, output_file)
        raise AssertionError("unreachable")

    @staticmethod
    async def _run_session(
        connecting: Any,
        setup: Dict[str, Any],
        lines: List[_DialogueLine],
        session: _FullDuplexSession,
        limits: _Limits,
    ) -> None:
        """One session: send the setup, then the script once ready, while
        reading every server message until end_of_stream."""
        try:
            ws = await connecting
        except asyncio.TimeoutError as e:  # open_timeout, not the deadline
            raise RuntimeError("Gradium API error: connection timed out") from e
        async with ws:
            sender: Optional[asyncio.Task] = None

            async def send_script() -> None:
                for line in lines:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "text",
                                "text": line.text,
                                "speaker_id": line.speaker_id,
                            }
                        )
                    )
                await ws.send(json.dumps({"type": "end_of_stream"}))

            try:
                await ws.send(json.dumps(setup))
                while True:
                    try:
                        raw = await asyncio.wait_for(
                            ws.recv(), timeout=limits.idle_timeout
                        )
                    except asyncio.TimeoutError:
                        raise _api_error(
                            f"no message from the server in {limits.idle_timeout:.0f}s",
                            session.request_id,
                        ) from None
                    was_ready = session.ready
                    if session.handle(raw):
                        break
                    if session.ready and not was_ready:
                        sender = asyncio.create_task(send_script())
                if sender is not None:
                    await sender  # surfaces a failed send
            except ConnectionClosed as e:
                raise session.closed(
                    e.rcvd.code if e.rcvd else None,
                    e.rcvd.reason if e.rcvd else None,
                ) from e
            finally:
                if sender is not None:
                    if not sender.done():
                        sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)

    def _dialogue_response(
        self,
        session: _FullDuplexSession,
        lines: List[_DialogueLine],
        model_name: str,
        output_file: Optional[Union[str, Path]],
    ) -> AudioResponse:
        audio = _wav(session.pcm, session.sample_rate)
        duration = len(session.pcm) / 2 / session.sample_rate
        session.pcm = bytearray()  # release the buffer before returning
        if output_file:
            self.save_audio(audio, output_file)
        return AudioResponse(
            audio_data=audio,
            duration=duration,
            content_type="audio/wav",
            model=model_name,
            voice="multi-speaker",
            provider=self.provider,
            metadata={
                "request_id": session.request_id,
                # A speaker with no words usually means a line went to the
                # wrong speaker; the server doesn't report it as an error.
                "silent_speakers": session.silent_speakers(lines),
            },
        )
