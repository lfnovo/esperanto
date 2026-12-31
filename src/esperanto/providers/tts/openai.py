"""OpenAI Text-to-Speech provider implementation.

``OpenAILegacyTextToSpeechModel`` holds the request logic for OpenAI's
``/audio/speech`` endpoint and is shared by every service that speaks that
request format (``openrouter``, ``openai-compatible`` and the ``openai``
provider's non-Realtime models). ``OpenAITextToSpeechModel`` is the ``openai``
provider itself: it sends Realtime models (``gpt-realtime-2.1-mini`` and others)
through the Realtime API and every other model through ``/audio/speech``, with a
warning that OpenAI retires those models on 2027-01-06.
"""
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from esperanto.utils.connect import wrap_error
from esperanto.utils.deprecation import DeprecatedClassAttribute

from .base import AudioResponse, Model, TextToSpeechModel, Voice
from .openai_realtime import OpenAIRealtimeSpeechMixin, is_realtime_model

RESPONSE_FORMAT_TO_CONTENT_TYPE = {
    "mp3": "audio/mp3",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}


OPENAI_TTS_RETIREMENT_WARNING = (
    "OpenAI retires the text-to-speech models served by /v1/audio/speech on "
    "2027-01-06. Use a Realtime model with the same 'openai' provider instead, "
    "for example AIFactory.create_text_to_speech('openai', 'gpt-realtime-2.1-mini')."
)


class OpenAILegacyTextToSpeechModel(TextToSpeechModel):
    """Shared implementation of OpenAI's ``/audio/speech`` endpoint.

    ``OpenAITextToSpeechModel`` (``openai``), ``OpenRouterTextToSpeechModel`` and
    ``OpenAICompatibleTextToSpeechModel`` inherit from this class. It emits no
    retirement warning: the retirement concerns OpenAI's own models, not the
    other services that reuse the request format.

    Available voices: alloy, echo, fable, onyx, nova, shimmer
    """

    _ERROR_PREFIX = "OpenAI API error"

    
    DEFAULT_MODEL = "tts-1"
    DEFAULT_VOICE = "alloy"
    AVAILABLE_VOICES = DeprecatedClassAttribute(
        ["alloy", "echo", "fable", "onyx", "nova", "shimmer"],
        "Use the available_voices property instead.",
    )
    PROVIDER = "openai"
    
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """Initialize OpenAI TTS provider.

        Args:
            model_name: Name of the model to use (default: tts-1)
            api_key: OpenAI API key. If not provided, will try to get from OPENAI_API_KEY env var
            base_url: Optional base URL for the API
            config: Additional configuration options
            **kwargs: The same options as keyword arguments; they win over config
        """
        merged = {**(config or {}), **kwargs}
        # Popped even when the argument is given: the base class would copy the
        # config value over it.
        config_api_key = merged.pop("api_key", None)
        config_base_url = merged.pop("base_url", None)
        super().__init__(
            model_name=model_name,
            api_key=api_key or config_api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or config_base_url,
            config=merged,
        )
        
        # Set base URL
        self.base_url = (self.base_url or "https://api.openai.com/v1").rstrip("/")
        
        # Initialize HTTP clients with configurable timeout
        self._create_http_clients()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for OpenAI API requests."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        # Organization is optional for TTS models
        if hasattr(self, 'organization') and self.organization:
            headers["OpenAI-Organization"] = self.organization
        return headers

    @property
    def available_voices(self) -> Dict[str, Voice]:
        """Get available voices from OpenAI TTS.

        Returns:
            Dict[str, Voice]: Dictionary of available voices with their information
        """
        voices = {
            "alloy": Voice(
                name="alloy",
                id="alloy",
                gender="NEUTRAL",
                language_code="en-US",
                description="Neutral and balanced voice"
            ),
            "echo": Voice(
                name="echo",
                id="echo",
                gender="MALE",
                language_code="en-US",
                description="Mature and deep voice"
            ),
            "fable": Voice(
                name="fable",
                id="fable",
                gender="FEMALE",
                language_code="en-US",
                description="Warm and expressive voice"
            ),
            "onyx": Voice(
                name="onyx",
                id="onyx",
                gender="MALE",
                language_code="en-US",
                description="Smooth and authoritative voice"
            ),
            "nova": Voice(
                name="nova",
                id="nova",
                gender="FEMALE",
                language_code="en-US",
                description="Energetic and bright voice"
            ),
            "shimmer": Voice(
                name="shimmer",
                id="shimmer",
                gender="FEMALE",
                language_code="en-US",
                description="Clear and professional voice"
            ),
        }
        return voices

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return self.PROVIDER

    def _get_default_model(self) -> str:
        """Get the default model name."""
        return self.DEFAULT_MODEL

    def _get_models(self) -> List[Model]:
        """List all available models for this provider."""
        response = self.client.get(
            f"{self.base_url}/models",
            headers=self._get_headers()
        )
        self._handle_error(response)
        
        models_data = response.json()
        return [
            Model(
                id=model["id"],
                owned_by=model.get("owned_by", "openai"),
                context_window=None,  # Audio models don't have context windows
            )
            for model in models_data["data"]
            if self._lists_model(model["id"])
        ]

    @staticmethod
    def _lists_model(model_id: str) -> bool:
        """Whether ``_get_models`` reports this model as a speech model."""
        return model_id.startswith("tts")

    def _get_default_voice(self) -> str:
        return self.DEFAULT_VOICE

    def generate_speech(
        self,
        text: str,
        voice: Optional[str] = None,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> AudioResponse:
        """Generate speech from text using OpenAI's Text-to-Speech API.

        Args:
            text: Text to convert to speech
            voice: Voice to use (default: "alloy")
            output_file: Optional path to save the audio file
            **kwargs: Additional parameters to pass to the OpenAI API

        Returns:
            AudioResponse containing the audio data and metadata

        Raises:
            ValueError: If text or voice is not a non-empty string
            RuntimeError: If speech generation fails
        """
        voice = self._resolve_voice(voice)
        self.validate_parameters(text, voice)
        try:
            response_format = kwargs.pop("response_format", "mp3")

            # Prepare request payload
            payload = {
                "model": self.model_name,
                "voice": voice,
                "input": text,
                "response_format": response_format,
                **kwargs
            }

            # Generate speech
            response = self.client.post(
                f"{self.base_url}/audio/speech",
                headers=self._get_headers(),
                json=payload
            )
            self._handle_error(response)

            # Get audio data (binary content)
            audio_data = response.content

            # Save to file if specified
            if output_file:
                self.save_audio(audio_data, output_file)

            content_type = RESPONSE_FORMAT_TO_CONTENT_TYPE.get(
                response_format, f"audio/{response_format}"
            )
            return AudioResponse(
                audio_data=audio_data,
                content_type=content_type,
                model=self.model_name,
                voice=voice,
                provider=self.PROVIDER,
                metadata={"text": text}
            )

        except Exception as e:
            raise wrap_error(f"Failed to generate speech: {str(e)}", e) from e

    async def agenerate_speech(
        self,
        text: str,
        voice: Optional[str] = None,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> AudioResponse:
        """Generate speech from text using OpenAI's Text-to-Speech API asynchronously.

        Args:
            text: Text to convert to speech
            voice: Voice to use (default: "alloy")
            output_file: Optional path to save the audio file
            **kwargs: Additional parameters to pass to the OpenAI API

        Returns:
            AudioResponse containing the audio data and metadata

        Raises:
            ValueError: If text or voice is not a non-empty string
            RuntimeError: If speech generation fails
        """
        voice = self._resolve_voice(voice)
        self.validate_parameters(text, voice)
        try:
            response_format = kwargs.pop("response_format", "mp3")

            # Prepare request payload
            payload = {
                "model": self.model_name,
                "voice": voice,
                "input": text,
                "response_format": response_format,
                **kwargs
            }

            # Generate speech
            response = await self.async_client.post(
                f"{self.base_url}/audio/speech",
                headers=self._get_headers(),
                json=payload
            )
            self._handle_error(response)

            # Get audio data (binary content)
            audio_data = response.content

            # Save to file if specified
            if output_file:
                self.save_audio(audio_data, output_file)

            content_type = RESPONSE_FORMAT_TO_CONTENT_TYPE.get(
                response_format, f"audio/{response_format}"
            )
            return AudioResponse(
                audio_data=audio_data,
                content_type=content_type,
                model=self.model_name,
                voice=voice,
                provider=self.PROVIDER,
                metadata={"text": text}
            )

        except Exception as e:
            raise wrap_error(f"Failed to generate speech: {str(e)}", e) from e


class OpenAITextToSpeechModel(OpenAIRealtimeSpeechMixin, OpenAILegacyTextToSpeechModel):
    """OpenAI Text-to-Speech provider (``openai``).

    The model decides which OpenAI endpoint serves the call, so callers only
    pick a model:

    - Realtime models (names containing ``realtime``, for example
      ``gpt-realtime-2.1-mini``) go through the Realtime API, one session per
      call (see ``OpenAIRealtimeSpeechMixin``). Output formats: ``mp3`` (needs
      the ``mp3`` extra), ``wav``, ``pcm``; ``speed`` 0.25 to 1.5;
      ``instructions``. Esperanto keeps no list of their voices.
    - Every other model (``tts-1``, ``tts-1-hd``, ``gpt-4o-mini-tts``) goes
      through ``/audio/speech`` and emits a ``FutureWarning`` on every call:
      OpenAI retires those models on 2027-01-06. Once OpenAI turns one off,
      OpenAI's own error is surfaced.

    Created directly with no model, it keeps using ``tts-1``; the factory
    requires a model.
    """

    @property
    def uses_realtime(self) -> bool:
        """Whether this model is served by OpenAI's Realtime API."""
        return is_realtime_model(self.model_name)

    @property
    def available_voices(self) -> Dict[str, Voice]:
        """Voices of the ``/audio/speech`` models; empty for Realtime models.

        OpenAI's Realtime voice list changes over time and differs from the
        ``/audio/speech`` one; a hard-coded copy would go stale (see #356).
        """
        if self.uses_realtime:
            return {}
        return super().available_voices

    @staticmethod
    def _lists_model(model_id: str) -> bool:
        return model_id.startswith("tts") or is_realtime_model(model_id)

    def generate_speech(
        self,
        text: str,
        voice: Optional[str] = None,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> AudioResponse:
        """Generate speech with the endpoint that serves this model.

        Realtime models accept ``response_format`` ("mp3", "wav", "pcm"),
        ``speed`` (0.25 to 1.5) and ``instructions``; any other parameter
        raises ``ValueError``. Other models warn about the 2027-01-06
        retirement and accept the ``/audio/speech`` parameters.
        """
        voice = self._resolve_voice(voice)
        if self.uses_realtime:
            return self._realtime_generate_speech(text, voice, output_file, **kwargs)
        _warn_retirement()
        return super().generate_speech(text, voice, output_file, **kwargs)

    async def agenerate_speech(
        self,
        text: str,
        voice: Optional[str] = None,
        output_file: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> AudioResponse:
        """Async version of ``generate_speech``."""
        voice = self._resolve_voice(voice)
        if self.uses_realtime:
            return await self._realtime_agenerate_speech(
                text, voice, output_file, **kwargs
            )
        _warn_retirement()
        return await super().agenerate_speech(text, voice, output_file, **kwargs)


def _warn_retirement() -> None:
    """Emit the retirement warning, pointing at the caller's line."""
    # stacklevel=3: this helper, then generate_speech, then the caller. When
    # asyncio runs agenerate_speech directly (asyncio.run, create_task, gather),
    # there is no calling line, so the warning points into asyncio instead; it
    # is still emitted, but the default filter shows it once for that location.
    warnings.warn(OPENAI_TTS_RETIREMENT_WARNING, FutureWarning, stacklevel=3)
