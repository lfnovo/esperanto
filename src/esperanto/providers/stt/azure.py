"""Azure OpenAI speech-to-text provider."""

import os
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, List, Optional, Union

import httpx

from esperanto.common_types import (
    Model,
    TranscriptionResponse,
)
from esperanto.providers.stt.base import (
    _WHISPER_SEGMENT_METADATA_KEYS,
    SpeechToTextModel,
    _audio_filename,
    _build_transcription_response,
    _guess_audio_content_type,
    _resolve_transcription_response_format,
)


@dataclass
class AzureSpeechToTextModel(SpeechToTextModel):
    """Azure OpenAI Speech-to-Text implementation using direct HTTP."""

    def __post_init__(self):
        """Initialize with Azure-specific configuration."""
        # Saved first: the parent's post_init copies the config value over it
        api_key = self.api_key

        # Call parent's post_init to handle config initialization
        super().__post_init__()

        # Resolve configuration with priority: argument → config dict → modality env var → generic env var
        self.api_key = (
            api_key or
            self._config.get("api_key") or
            os.getenv("AZURE_OPENAI_API_KEY_STT") or
            os.getenv("AZURE_OPENAI_API_KEY")
        )

        self.azure_endpoint = (
            self.base_url or
            self._config.get("azure_endpoint") or
            os.getenv("AZURE_OPENAI_ENDPOINT_STT") or
            os.getenv("AZURE_OPENAI_ENDPOINT")
        )
        if self.azure_endpoint:
            self.azure_endpoint = self.azure_endpoint.rstrip("/")

        self.api_version = (
            self._config.get("api_version") or
            os.getenv("AZURE_OPENAI_API_VERSION_STT") or
            os.getenv("AZURE_OPENAI_API_VERSION")
        )

        # deployment_name is model_name for Azure
        self.deployment_name = self.model_name or self._get_default_model()

        # Validate required parameters
        if not self.api_key:
            raise ValueError(
                "Azure OpenAI API key not found. Set AZURE_OPENAI_API_KEY_STT "
                "or AZURE_OPENAI_API_KEY environment variable, or provide in config."
            )
        if not self.azure_endpoint:
            raise ValueError(
                "Azure OpenAI endpoint not found. Set AZURE_OPENAI_ENDPOINT_STT "
                "or AZURE_OPENAI_ENDPOINT environment variable, or provide in config."
            )
        if not self.api_version and not self._is_v1_endpoint:
            raise ValueError(
                "Azure OpenAI API version not found. Set AZURE_OPENAI_API_VERSION_STT "
                "or AZURE_OPENAI_API_VERSION environment variable, or provide in config. "
                "Alternatively, point the endpoint at the v1 API (ending in "
                "'/openai/v1'), which does not require an API version."
            )

        # Initialize httpx clients with configurable timeout
        self._create_http_clients()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for Azure API requests."""
        return {
            "api-key": self.api_key or "",  # Azure uses api-key, not Bearer
        }

    @property
    def _is_v1_endpoint(self) -> bool:
        """Whether the endpoint targets Azure's v1 GA API (``.../openai/v1``)."""
        return (self.azure_endpoint or "").rstrip("/").endswith("/openai/v1")

    def _build_url(self, path: str) -> str:
        """Build the Azure OpenAI request URL.

        Classic: {endpoint}/openai/deployments/{deployment}/{path}?api-version={version}
        v1 (endpoint ends in /openai/v1): {endpoint}/{path}, with the deployment
        sent as ``model`` in the request and ``api-version`` only when configured.
        """
        endpoint = self.azure_endpoint.rstrip('/')
        if self._is_v1_endpoint:
            url = f"{endpoint}/{path}"
            if self.api_version:
                url += f"?api-version={self.api_version}"
            return url
        return f"{endpoint}/openai/deployments/{self.deployment_name}/{path}?api-version={self.api_version}"

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle HTTP error responses."""
        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Azure OpenAI API error: {error_message}")

    def _get_default_model(self) -> str:
        """Get the default model name."""
        return "whisper-1"

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return "azure"

    def _get_models(self) -> List[Model]:
        """List all available models for this provider.

        Note: Azure doesn't have a models API endpoint - it uses deployments.
        Returns an empty list since model discovery isn't available.
        """
        return []

    def get_model_name(self) -> str:
        """Get the model name (deployment name for Azure)."""
        return self.deployment_name

    def _get_api_kwargs(
        self, language: Optional[str] = None, prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get kwargs for the Azure OpenAI transcription request.

        Requests ``verbose_json`` for Whisper deployments so segments and
        duration are returned, matching the OpenAI provider. Azure serves the
        ``gpt-4o-*-transcribe`` family through the same deployment API and those
        models reject ``verbose_json``, so anything not recognizable as Whisper
        gets ``json`` instead.

        Azure deployment names are user-chosen and need not mention the
        underlying model, so a Whisper deployment named e.g. ``prod-stt`` falls
        through to ``json`` and loses its segments. Set
        ``config={"response_format": "verbose_json"}`` to force it.
        """
        data: Dict[str, Any] = {
            "model": self.deployment_name,
            "response_format": _resolve_transcription_response_format(
                self.deployment_name, self._config.get("response_format")
            ),
        }
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt
        return data

    def _build_response(
        self,
        response_data: Dict[str, Any],
        language: Optional[str] = None,
    ) -> TranscriptionResponse:
        """Build a TranscriptionResponse from an Azure OpenAI transcription payload.

        Tolerates both the Whisper ``verbose_json`` shape and the plain ``json``
        shape returned by the non-Whisper deployments — missing ``segments`` and
        ``duration`` stay ``None``.
        """
        return _build_transcription_response(
            response_data,
            model=self.deployment_name,
            provider=self.provider,
            metadata_keys=_WHISPER_SEGMENT_METADATA_KEYS,
            language_fallback=language,
        )

    def transcribe(
        self,
        audio_file: Union[str, BinaryIO],
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> TranscriptionResponse:
        """Transcribe audio using Azure OpenAI."""
        url = self._build_url("audio/transcriptions")

        # Prepare API kwargs (response_format resolved per deployment)
        data = self._get_api_kwargs(language=language, prompt=prompt)

        # Handle file input
        filename = _audio_filename(audio_file)
        if isinstance(audio_file, str):
            # For file path, open and send as multipart form data
            with open(audio_file, "rb") as f:
                files: Dict[str, Any] = {"file": (filename, f, _guess_audio_content_type(filename))}
                response = self.client.post(
                    url,
                    headers=self._get_headers(),
                    files=files,
                    data=data
                )
        else:
            # For BinaryIO, send the file object directly
            files = {"file": (filename, audio_file, _guess_audio_content_type(filename))}
            response = self.client.post(
                url,
                headers=self._get_headers(),
                files=files,
                data=data
            )

        self._handle_error(response)
        response_data = response.json()

        return self._build_response(response_data, language=language)

    async def atranscribe(
        self,
        audio_file: Union[str, BinaryIO],
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> TranscriptionResponse:
        """Async transcribe audio using Azure OpenAI."""
        url = self._build_url("audio/transcriptions")

        # Prepare API kwargs (response_format resolved per deployment)
        data = self._get_api_kwargs(language=language, prompt=prompt)

        # Handle file input
        filename = _audio_filename(audio_file)
        if isinstance(audio_file, str):
            # For file path, open and send as multipart form data
            with open(audio_file, "rb") as f:
                files: Dict[str, Any] = {"file": (filename, f, _guess_audio_content_type(filename))}
                response = await self.async_client.post(
                    url,
                    headers=self._get_headers(),
                    files=files,
                    data=data
                )
        else:
            # For BinaryIO, send the file object directly
            files = {"file": (filename, audio_file, _guess_audio_content_type(filename))}
            response = await self.async_client.post(
                url,
                headers=self._get_headers(),
                files=files,
                data=data
            )

        self._handle_error(response)
        response_data = response.json()

        return self._build_response(response_data, language=language)
