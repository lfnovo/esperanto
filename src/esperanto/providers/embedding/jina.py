"""Jina AI embedding model implementation."""

import os
from typing import Any, ClassVar, Dict, List, Mapping, Optional

import httpx

from esperanto.common_types import Model
from esperanto.common_types.task_type import EmbeddingTaskType
from esperanto.utils.connect import _warn_deprecated_config
from esperanto.utils.embedding import decode_embedding_batch

from .base import EmbeddingModel


class JinaEmbeddingModel(EmbeddingModel):
    """Jina AI embeddings with native support for all advanced features."""

    # Jina's embeddings API accepts up to 2048 inputs per request.
    MAX_BATCH_SIZE: ClassVar[int] = 2048

    # Jina supports all advanced features natively
    SUPPORTED_FEATURES = ["task_type", "late_chunking", "output_dimensions", "truncate_at_max_length"]

    # Task type mapping from universal enum to Jina API values
    TASK_MAPPING = {
        EmbeddingTaskType.RETRIEVAL_QUERY: "retrieval.query",
        EmbeddingTaskType.RETRIEVAL_DOCUMENT: "retrieval.passage",
        EmbeddingTaskType.SIMILARITY: "text-matching",
        EmbeddingTaskType.CLASSIFICATION: "classification",
        EmbeddingTaskType.CLUSTERING: "separation",
        EmbeddingTaskType.CODE_RETRIEVAL: "code.query",
        EmbeddingTaskType.DEFAULT: None
    }

    def __init__(self, **kwargs):
        """Initialize Jina embedding model.

        Args:
            **kwargs: Configuration parameters including:
                - api_key: Jina API key (or set JINA_API_KEY env var)
                - model_name: Model to use (default: jina-embeddings-v3)
                - base_url: API base URL (default: https://api.jina.ai/v1); /embeddings is appended
                - config: Dict with task_type, late_chunking, output_dimensions, etc.
        """
        super().__init__(**kwargs)
        self.api_key = (
            self.api_key
            or os.getenv("JINA_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Jina API key not found. Please set the JINA_API_KEY environment "
                "variable or pass it as 'api_key' parameter."
            )
        self.base_url = (self.base_url or "https://api.jina.ai/v1").rstrip("/")
        if self.base_url.endswith("/embeddings"):
            # base_url used to be the full endpoint; accept that form during 2.x.
            self.base_url = self.base_url[: -len("/embeddings")].rstrip("/")
            _warn_deprecated_config(
                "Passing the full endpoint as base_url to the Jina embedding "
                "provider is deprecated and will be removed in 3.0. Drop the "
                "/embeddings suffix and pass the prefix, such as "
                "base_url='https://api.jina.ai/v1'."
            )

        # Initialize HTTP clients with configurable timeout
        self._create_http_clients()

    def _apply_task_optimization(self, texts: List[str]) -> List[str]:
        """Jina handles task optimization natively via API."""
        # Don't apply prefix - Jina API handles this natively
        return texts

    def _apply_late_chunking(self, texts: List[str], max_chunk_size: int = 8192) -> List[str]:
        """Jina handles late chunking natively via API."""
        # Don't chunk here - Jina API handles this natively
        return texts

    def _get_headers(self) -> Dict[str, str]:
        """Get request headers."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def _map_task_type(self) -> Optional[str]:
        """Map universal task type to Jina-specific value."""
        if not self.task_type:
            return None
        return self.TASK_MAPPING.get(self.task_type)

    def _build_request_payload(
        self, texts: List[str], call_options: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        """Build request payload for Jina API.

        Args:
            texts: List of texts to embed.
            call_options: Options given in the call; they win over the config.

        Returns:
            Request payload dict.
        """
        call_options = call_options or {}

        # Clean texts using base class method
        cleaned_texts = [self._clean_text(text) for text in texts]

        # Build Jina-specific payload
        input_data = [{"text": text} for text in cleaned_texts]

        payload = {
            "model": self.get_model_name(),
            "input": input_data
        }

        # Map and add task type if specified
        if self.task_type:
            jina_task = self._map_task_type()
            if jina_task:
                payload["task"] = jina_task

        # Add other advanced features - all natively supported
        if self._resolve_option("late_chunking", call_options):
            payload["late_chunking"] = True  # type: ignore[assignment]

        if self._resolve_option("truncate_at_max_length", call_options):
            payload["truncate"] = True  # type: ignore[assignment]

        if self.output_dimensions:
            payload["dimensions"] = self.output_dimensions  # type: ignore[assignment]

        return payload

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle error responses from Jina API.

        Args:
            response: HTTP response object.

        Raises:
            RuntimeError: With details from the error response.
        """
        try:
            error = response.json()["error"]
            error_message = error["message"]
            if not error_message:
                raise ValueError("empty error message")
            error_type = error.get("type", "Unknown")
        except (AttributeError, KeyError, TypeError, ValueError):
            # Other shapes, like {"detail": "..."}: show the body as it is.
            raise RuntimeError(f"Jina API error: {response.status_code} - {response.text}")
        raise RuntimeError(f"Jina API error ({error_type}): {error_message}")

    def embed(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Create embeddings for the given texts.

        Args:
            texts: List of texts to create embeddings for.
            **kwargs: ``late_chunking`` and ``truncate_at_max_length`` win over the
                config. Other arguments are not used.

        Returns:
            List of embeddings, one for each input text.
        """
        if not texts:
            return []

        results: List[List[float]] = []
        for batch in self._iter_embed_batches(texts, kwargs):
            payload = self._build_request_payload(batch, kwargs)

            try:
                response = self.client.post(
                    f"{self.base_url}/embeddings",
                    json=payload,
                    headers=self._get_headers()
                )

                if response.status_code != 200:
                    self._handle_error(response)

                results.extend(
                    decode_embedding_batch(response.json(), len(batch), offset=len(results))
                )

            except httpx.TimeoutException:
                raise RuntimeError("Request to Jina API timed out")
            except httpx.RequestError as e:
                raise RuntimeError(f"Network error calling Jina API: {str(e)}")
            finally:
                pass  # Client is reused, don't close

        return results

    async def aembed(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Create embeddings for the given texts asynchronously.

        Args:
            texts: List of texts to create embeddings for.
            **kwargs: ``late_chunking`` and ``truncate_at_max_length`` win over the
                config. Other arguments are not used.

        Returns:
            List of embeddings, one for each input text.
        """
        if not texts:
            return []

        results: List[List[float]] = []
        for batch in self._iter_embed_batches(texts, kwargs):
            payload = self._build_request_payload(batch, kwargs)

            try:
                response = await self.async_client.post(
                    f"{self.base_url}/embeddings",
                    json=payload,
                    headers=self._get_headers()
                )

                if response.status_code != 200:
                    self._handle_error(response)

                results.extend(
                    decode_embedding_batch(response.json(), len(batch), offset=len(results))
                )

            except httpx.TimeoutException:
                raise RuntimeError("Request to Jina API timed out")
            except httpx.RequestError as e:
                raise RuntimeError(f"Network error calling Jina API: {str(e)}")

        return results

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return "jina"

    def _get_models(self) -> List[Model]:
        """List available Jina embedding models."""
        return [
            Model(
                id="jina-embeddings-v4",
                owned_by="jina",
                context_window=8192),
            Model(
                id="jina-embeddings-v3",
                owned_by="jina",
                context_window=8192),
            Model(
                id="jina-embeddings-v2-base-en",
                owned_by="jina",
                context_window=8192),
            Model(
                id="jina-embeddings-v2-small-en",
                owned_by="jina",
                context_window=8192),
            Model(
                id="jina-embeddings-v2-base-multilingual",
                owned_by="jina",
                context_window=8192),
            Model(
                id="jina-clip-v1",
                owned_by="jina",
                context_window=None,  # Multimodal model
            ),
            Model(
                id="jina-clip-v2",
                owned_by="jina",
                context_window=None,  # Multimodal model
            ),
        ]

    def _get_default_model(self) -> str:
        """Get the default model name."""
        return "jina-embeddings-v3"
