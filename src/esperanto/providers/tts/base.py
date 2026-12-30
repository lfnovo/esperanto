"""Base text-to-speech model interface."""

import inspect
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from esperanto.common_types import Model
from esperanto.common_types.tts import AudioResponse, Voice
from esperanto.utils.connect import HttpConnectionMixin
from esperanto.utils.deprecation import DeprecatedClassAttribute

_SSML_TAGS_NOTE = (
    "It has no replacement: Esperanto never reads it. Check the provider's "
    "documentation for the SSML tags it accepts."
)


@dataclass
class TextToSpeechModel(HttpConnectionMixin, ABC):
    """Base class for text-to-speech models.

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

    # Common SSML tags supported across providers
    COMMON_SSML_TAGS = DeprecatedClassAttribute(
        [
            "speak",
            "break",
            "emphasis",
            "prosody",
            "say-as",
            "voice",
            "audio",
            "p",
            "s",
            "phoneme",
            "sub",
        ],
        _SSML_TAGS_NOTE,
    )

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
    def generate_speech(
        self,
        text: str,
        voice: str,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> AudioResponse:
        """Generate speech from text.

        Args:
            text: The text to convert to speech.
            voice: The voice ID or name to use.
            output_file: Optional path to save the audio file.
            **kwargs: Additional provider-specific parameters.

        Returns:
            AudioResponse containing the audio data and metadata.

        Raises:
            ValueError: If the input parameters are invalid.
            RuntimeError: If speech generation fails.
        """
        pass

    @abstractmethod
    async def agenerate_speech(
        self,
        text: str,
        voice: str,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> AudioResponse:
        """Async version of generate_speech."""
        pass

    @property
    @abstractmethod
    def available_voices(self) -> Dict[str, Voice]:
        """Get available voices for this TTS provider.

        Returns:
            Dict[str, Voice]: Dictionary of available voices with their information.
        """
        pass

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
        provider_name = getattr(self, "provider", self.__class__.__name__)
        warnings.warn(
            f"The `.models` property is deprecated and will be removed in 3.0. "
            f"Use AIFactory.get_provider_models('{provider_name}') instead for static "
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

    def _get_provider_type(self) -> str:
        """Return provider type for timeout configuration.

        Returns:
            str: "text_to_speech" for TTS providers
        """
        return "text_to_speech"

    def get_supported_tags(self) -> List[str]:
        """Get list of supported SSML tags for this provider.

        Deprecated: will be removed in 3.0.

        Returns:
            List of supported SSML tag names.
        """
        self._warn_supported_tags_deprecated()
        tags = inspect.getattr_static(self, "COMMON_SSML_TAGS")
        if isinstance(tags, DeprecatedClassAttribute):
            return tags.value  # one warning per call, not two
        return self.COMMON_SSML_TAGS

    @staticmethod
    def _warn_supported_tags_deprecated() -> None:
        warnings.warn(
            "get_supported_tags() is deprecated and will be removed in 3.0. "
            f"{_SSML_TAGS_NOTE}",
            DeprecationWarning,
            stacklevel=3,
        )

    def _get_default_voice(self) -> Optional[str]:
        """Return the default voice when none is passed, or None if voice is required."""
        return None

    def _resolve_voice(self, voice: Optional[str]) -> str:
        """Resolve an omitted/None voice to the provider's default, or raise if required."""
        if voice is None:
            default = self._get_default_voice()
            if default is not None:
                return default
            raise ValueError("Voice must be a non-empty string")
        return voice

    def validate_parameters(
        self, text: str, voice: str, model: Optional[str] = None
    ) -> None:
        """Validate input parameters before generating speech.

        Args:
            text: Input text to validate
            voice: Voice ID/name to validate
            model: Optional model name to validate

        Raises:
            ValueError: If any parameters are invalid
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")

        if not voice or not isinstance(voice, str):
            raise ValueError("Voice must be a non-empty string")

        if model and not isinstance(model, str):
            raise ValueError("Model must be a string")

    def save_audio(self, audio_data: bytes, output_file: Union[str, Path]) -> str:
        """Save audio data to a file.

        Args:
            audio_data: Raw audio data in bytes
            output_file: Path to save the audio file

        Returns:
            Absolute path to the saved file

        Raises:
            IOError: If saving the file fails
        """
        output_path = Path(output_file).absolute()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(output_path, "wb") as f:
                f.write(audio_data)
            return str(output_path)
        except IOError as e:
            raise IOError(f"Failed to save audio file: {str(e)}") from e
