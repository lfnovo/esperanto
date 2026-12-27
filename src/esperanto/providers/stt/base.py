"""Base speech-to-text model interface."""

import mimetypes
import os
import pathlib
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Union

from esperanto.common_types import (
    Model,
    TranscriptionResponse,
    TranscriptionSegment,
    TranscriptionUsage,
)
from esperanto.utils.connect import HttpConnectionMixin

_AUDIO_CONTAINER_EXTENSIONS = {
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".m4a": "audio/mp4",
}

# Whisper model-family per-segment fields surfaced via TranscriptionSegment.metadata
# rather than promoted to first-class fields. Reused by OpenAI, Groq (inherited),
# and Azure providers. See decision D-010 (per-item metadata).
_WHISPER_SEGMENT_METADATA_KEYS = (
    "id",
    "seek",
    "tokens",
    "temperature",
    "avg_logprob",
    "compression_ratio",
    "no_speech_prob",
)


# Formats whose response body is not JSON, so no provider can map them.
_NON_JSON_RESPONSE_FORMATS = ("text", "srt", "vtt", "lrc")


def _resolve_transcription_response_format(
    model_name: str,
    override: Optional[str] = None,
) -> str:
    """Pick the ``response_format`` to request for a transcription model.

    ``verbose_json`` (segments + duration) is a Whisper-family capability. Every
    other transcription model served by the OpenAI-compatible
    ``/audio/transcriptions`` endpoint — ``gpt-4o-transcribe``,
    ``gpt-transcribe``, ``gpt-4o-transcribe-diarize``, and whatever ships next —
    rejects it with a 400 before transcription starts.

    So the check is an allowlist, not a denylist: an unrecognized model degrades
    to ``json`` (segments and duration stay ``None``) instead of failing
    outright. ``override`` — ``config["response_format"]`` — wins over both, and
    is the escape hatch for Azure deployments whose user-chosen name doesn't
    reveal the underlying model.

    Raises:
        ValueError: If ``override`` asks for a format that is not JSON.
    """
    if override in _NON_JSON_RESPONSE_FORMATS:
        raise ValueError(
            f"response_format={override!r} is not supported for speech-to-text: "
            "the response must be JSON. Use 'json' or 'verbose_json'."
        )
    if override:
        return override
    return "verbose_json" if "whisper" in model_name.lower() else "json"


def _audio_filename(
    audio_file: Union[str, BinaryIO], default: str = "audio.mp3"
) -> str:
    """Return the file name to send for a path or a file object.

    Only the base name is returned: the directories are local to the caller.

    ``default`` is used when there is no name to tell the format from. Temporary
    files, such as the ``.file`` of a FastAPI/Starlette ``UploadFile``, report
    ``None`` or an integer file descriptor, and ``NamedTemporaryFile()`` has a
    name without an extension.
    """
    name = audio_file if isinstance(audio_file, str) else getattr(audio_file, "name", None)
    if name and isinstance(name, (str, bytes, os.PathLike)):
        filename = os.path.basename(os.fsdecode(name))
        if pathlib.Path(filename).suffix:
            return filename
    return default


def _guess_audio_content_type(filename: Optional[str]) -> str:
    """Guess audio MIME type from filename, falling back to audio/mpeg.

    Returns audio/mpeg as a safe default when filename is None or empty
    (e.g., a BinaryIO whose ``.name`` attribute is explicitly None).
    """
    if not filename:
        return "audio/mpeg"
    ext = pathlib.Path(filename).suffix.lower()
    if ext in _AUDIO_CONTAINER_EXTENSIONS:
        return _AUDIO_CONTAINER_EXTENSIONS[ext]
    mime_type, _ = mimetypes.guess_type(filename)
    if mime_type and mime_type.startswith("audio/"):
        return mime_type
    return "audio/mpeg"


def _build_segments(
    raw_segments: Optional[Sequence[Dict[str, Any]]],
    *,
    provider: str,
    metadata_keys: Sequence[str],
    text_key: str = "text",
) -> Optional[List[TranscriptionSegment]]:
    """Map the provider's timestamped items into :class:`TranscriptionSegment`.

    Returns ``None`` when there are no items. When any item lacks ``start`` or
    ``end`` it warns and returns ``None`` too: a made-up time would look real
    (decision D-011), a partial list would hide a gap, and the transcript itself
    is still good.
    """
    if not raw_segments:
        return None
    if any(
        segment.get("start") is None or segment.get("end") is None
        for segment in raw_segments
    ):
        warnings.warn(
            f"{provider} returned segments without start or end times; "
            "`segments` is None for this transcription.",
            UserWarning,
            stacklevel=2,
        )
        return None
    return [
        TranscriptionSegment(
            text=segment.get(text_key, ""),
            start=float(segment["start"]),
            end=float(segment["end"]),
            metadata={key: segment[key] for key in metadata_keys if key in segment}
            or None,
        )
        for segment in raw_segments
    ]


def _build_transcription_response(
    response_data: Dict[str, Any],
    *,
    model: str,
    provider: str,
    metadata_keys: Sequence[str],
    usage: Optional[TranscriptionUsage] = None,
    language_fallback: Optional[str] = None,
) -> TranscriptionResponse:
    """Map a verbose transcription payload into a :class:`TranscriptionResponse`.

    Handles the common shape returned by Whisper-family providers (OpenAI,
    Groq, Azure) and Mistral Voxtral. Each provider only needs to supply its
    own ``metadata_keys`` tuple and (for Mistral) a pre-built ``usage`` object.

    - ``segments`` is mapped into a list of :class:`TranscriptionSegment` with
      provider-specific per-segment extras routed through ``segment.metadata``
      per decision D-010. It is ``None`` when a segment comes without times.
    - ``duration`` is cast to float when present, ``None`` otherwise.
    - ``language`` falls back to ``language_fallback`` (typically the
      caller-supplied input language) when the provider doesn't echo a
      detected language.
    - ``usage`` is passed through verbatim; providers without an STT usage
      block simply leave it ``None``.
    """
    segments = _build_segments(
        response_data.get("segments"), provider=provider, metadata_keys=metadata_keys
    )

    duration_raw = response_data.get("duration")
    duration = float(duration_raw) if duration_raw is not None else None

    return TranscriptionResponse(
        text=response_data["text"],
        language=response_data.get("language") or language_fallback,
        duration=duration,
        usage=usage,
        model=model,
        provider=provider,
        segments=segments,
    )


@dataclass
class SpeechToTextModel(HttpConnectionMixin, ABC):
    """Base class for speech-to-text models.

    Attributes:
        model_name: Name of the model to use. If not provided, a default will be used.
        api_key: API key for the provider. If not provided, will try to get from environment.
        base_url: Optional base URL for the API endpoint.
        config: Additional configuration options.
        timeout: HTTP timeout in seconds. If not provided, will use default.
    """

    model_name: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
    base_url: Optional[str] = None
    config: Optional[Dict[str, Any]] = field(default=None, repr=False)
    timeout: Optional[float] = None
    _config: Dict[str, Any] = field(init=False, repr=False)

    def __post_init__(self):
        """Initialize configuration after dataclass initialization."""
        # Initialize config with default values
        self._config = {
            "model_name": self.model_name,
        }

        # Add timeout to config if provided as direct parameter
        if self.timeout is not None:
            self._config["timeout"] = self.timeout

        # Update with any provided config
        if hasattr(self, "config") and self.config:
            self._config.update(self.config)
            self._apply_config_attributes(self._config)

    @abstractmethod
    def transcribe(
        self,
        audio_file: Union[str, BinaryIO],
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> TranscriptionResponse:
        """Transcribe audio to text.

        Args:
            audio_file: Path to audio file or file-like object.
            language: Optional language code (e.g., 'en', 'es'). If not provided,
                     the model will try to detect the language.
            prompt: Optional text to guide the transcription.

        Returns:
            TranscriptionResponse containing the transcribed text and metadata.
        """
        pass

    @abstractmethod
    async def atranscribe(
        self,
        audio_file: Union[str, BinaryIO],
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> TranscriptionResponse:
        """Async transcribe audio to text.

        Args:
            audio_file: Path to audio file or file-like object.
            language: Optional language code (e.g., 'en', 'es'). If not provided,
                     the model will try to detect the language.
            prompt: Optional text to guide the transcription.

        Returns:
            TranscriptionResponse containing the transcribed text and metadata.
        """
        pass

    @property
    @abstractmethod
    def provider(self) -> str:
        """Get the provider name."""
        pass

    @abstractmethod
    def _get_default_model(self) -> str:
        """Get the default model name.

        Returns:
            str: The default model name.
        """
        pass

    def _get_provider_type(self) -> str:
        """Return provider type for timeout configuration.

        Returns:
            str: "speech_to_text" for STT providers
        """
        return "speech_to_text"

    @property
    def models(self) -> List[Model]:
        """List all available models for this provider.

        .. deprecated:: 2.8.0
            The `.models` property is deprecated and will be removed in 3.0.
            Use `AIFactory.get_provider_models(provider_name)` instead for static
            model discovery without creating provider instances.

        Returns:
            List[Model]: List of available models
        """
        warnings.warn(
            f"The `.models` property is deprecated and will be removed in 3.0. "
            f"Use AIFactory.get_provider_models('{self.provider}') instead for static "
            f"model discovery without creating provider instances.",
            DeprecationWarning,
            stacklevel=2
        )
        return self._get_models()

    @abstractmethod
    def _get_models(self) -> List[Model]:
        """Internal method to get available models.

        This method should be implemented by providers. The public `.models` property
        will emit a deprecation warning and call this method.

        Returns:
            List[Model]: List of available models
        """
        pass

    def get_model_name(self) -> str:
        """Get the model name.

        Returns:
            str: The model name.
        """
        # First try to get from config
        model_name = self._config.get("model_name")
        if model_name:
            return model_name

        # If not in config, use default
        return self._get_default_model()

    def _clean_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Remove None values from config dictionary."""
        return {k: v for k, v in config.items() if v is not None}
