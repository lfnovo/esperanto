"""OpenAI Text-to-Speech provider implementation.

``OpenAILegacyTextToSpeechModel`` holds the request logic for OpenAI's
``/audio/speech`` endpoint and is shared by every provider that speaks it
(``openai``, ``openrouter``, ``openai-compatible``). ``OpenAITextToSpeechModel``
is the ``openai`` provider itself, which also warns about OpenAI retiring that
endpoint's models. ``openrouter`` and ``openai-compatible`` subclass it with the
warning switched off.
"""
import os
import warnings
from pathlib import Path
from typing import ClassVar, Dict, List, Optional, Union

import httpx

from .base import AudioResponse, Model, TextToSpeechModel, Voice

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
    "2027-01-06. Use the 'openai-realtime' provider instead, for example "
    "AIFactory.create_text_to_speech('openai-realtime', 'gpt-realtime-2.1-mini')."
)


class OpenAILegacyTextToSpeechModel(TextToSpeechModel):
    """Shared implementation of OpenAI's ``/audio/speech`` endpoint.

    The ``openai`` provider, ``OpenRouterTextToSpeechModel`` and
    ``OpenAICompatibleTextToSpeechModel`` inherit from this class. It emits no
    retirement warning, so providers that only reuse the request format keep
    behaving as they do today.

    Available voices: alloy, echo, fable, onyx, nova, shimmer
    """
    
    DEFAULT_MODEL = "tts-1"
    DEFAULT_VOICE = "alloy"
    AVAILABLE_VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
    PROVIDER = "openai"
    
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs
    ):
        """Initialize OpenAI TTS provider.
        
        Args:
            model_name: Name of the model to use (default: tts-1)
            api_key: OpenAI API key. If not provided, will try to get from OPENAI_API_KEY env var
            base_url: Optional base URL for the API
            **kwargs: Additional configuration options
        """
        super().__init__(
            model_name=model_name,
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url,
            config=kwargs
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

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle HTTP error responses."""
        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"OpenAI API error: {error_message}")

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
            if model["id"].startswith("tts")
        ]

    def generate_speech(
        self,
        text: str,
        voice: str = "alloy",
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
            RuntimeError: If speech generation fails
        """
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
                output_file = Path(output_file)
                output_file.parent.mkdir(parents=True, exist_ok=True)
                output_file.write_bytes(audio_data)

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
            raise RuntimeError(f"Failed to generate speech: {str(e)}") from e

    async def agenerate_speech(
        self,
        text: str,
        voice: str = "alloy",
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
            RuntimeError: If speech generation fails
        """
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
                output_file = Path(output_file)
                output_file.parent.mkdir(parents=True, exist_ok=True)
                output_file.write_bytes(audio_data)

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
            raise RuntimeError(f"Failed to generate speech: {str(e)}") from e


class OpenAITextToSpeechModel(OpenAILegacyTextToSpeechModel):
    """OpenAI Text-to-Speech provider (``openai``), served by ``/audio/speech``.

    Every call emits a ``FutureWarning``: OpenAI retires the models served by
    ``/audio/speech`` on 2027-01-06. Models passed by name are sent as they are,
    and once OpenAI turns one off, OpenAI's own error is surfaced. Created
    directly with no model, it keeps using ``tts-1``. For new code, use the
    ``openai-realtime`` provider.

    ``OpenRouterTextToSpeechModel`` and ``OpenAICompatibleTextToSpeechModel``
    stay subclasses of this class, so existing ``isinstance`` checks keep
    working, but they set ``_RETIREMENT_WARNING = False``: the retirement
    concerns OpenAI's own endpoint, not theirs.
    """

    _RETIREMENT_WARNING: ClassVar[bool] = True

    def generate_speech(
        self,
        text: str,
        voice: str = "alloy",
        output_file: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> AudioResponse:
        """Generate speech, warning about the 2027-01-06 retirement first."""
        if self._RETIREMENT_WARNING:
            _warn_retirement()
        return super().generate_speech(text, voice, output_file, **kwargs)

    async def agenerate_speech(
        self,
        text: str,
        voice: str = "alloy",
        output_file: Optional[Union[str, Path]] = None,
        **kwargs
    ) -> AudioResponse:
        """Async generate speech, warning about the 2027-01-06 retirement first."""
        if self._RETIREMENT_WARNING:
            _warn_retirement()
        return await super().agenerate_speech(text, voice, output_file, **kwargs)


def _warn_retirement() -> None:
    """Emit the retirement warning, pointing at the caller's line."""
    # stacklevel=3: this helper, then generate_speech, then the caller. When
    # asyncio runs agenerate_speech directly (asyncio.run, create_task, gather),
    # there is no calling line, so the warning points into asyncio instead; it
    # is still emitted, but the default filter shows it once for that location.
    warnings.warn(OPENAI_TTS_RETIREMENT_WARNING, FutureWarning, stacklevel=3)
