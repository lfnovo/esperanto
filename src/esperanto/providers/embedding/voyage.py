"""Voyage AI embedding model provider."""

import os
from typing import Any, ClassVar, Dict, List

import httpx

from esperanto.common_types.task_type import EmbeddingTaskType
from esperanto.providers.embedding.base import EmbeddingModel, Model
from esperanto.utils.embedding import decode_embedding_batch


class VoyageEmbeddingModel(EmbeddingModel):
    """Voyage AI embedding model implementation."""

    # Voyage accepts up to 1000 inputs per embeddings request.
    MAX_BATCH_SIZE: ClassVar[int] = 1000

    SUPPORTED_FEATURES = ["task_type", "output_dimensions"]
    OUTPUT_DIMENSIONS_PARAM: ClassVar[str] = "output_dimension"

    # Voyage only distinguishes queries from documents.
    TASK_MAPPING = {
        EmbeddingTaskType.RETRIEVAL_QUERY: "query",
        EmbeddingTaskType.RETRIEVAL_DOCUMENT: "document",
    }

    def __init__(self, **kwargs):
        """Initialize the model.

        Args:
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(**kwargs)

        # Get API key
        self.api_key = (
            self.api_key
            or os.getenv("VOYAGE_API_KEY")
        )
        if not self.api_key:
            raise ValueError("Voyage API key not found")

        # Set base URL
        self.base_url = (self.base_url or "https://api.voyageai.com/v1").rstrip("/")

        # Initialize HTTP clients with configurable timeout
        self._create_http_clients()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for Voyage API requests."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle HTTP error responses."""
        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data["error"]["message"]
                if not error_message:
                    raise ValueError("empty error message")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Voyage API error: {error_message}")

    def _get_api_kwargs(self) -> Dict[str, Any]:
        """Get kwargs for API calls, with task_type sent as Voyage's input_type."""
        kwargs = super()._get_api_kwargs()
        kwargs.pop("task_type", None)
        input_type = self.TASK_MAPPING.get(self.task_type)
        if input_type:
            kwargs.setdefault("input_type", input_type)
        return kwargs

    def embed(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Create embeddings for the given texts.

        Args:
            texts: List of texts to create embeddings for.
            **kwargs: Additional arguments to pass to the embedding API.

        Returns:
            List of embeddings, one for each input text.
        """
        # Clean texts by replacing newlines with spaces
        texts = [self._clean_text(text) for text in texts]

        results: List[List[float]] = []
        for batch in self._iter_embed_batches(texts, kwargs):
            # Prepare request payload
            payload = {
                "input": batch,
                "model": self.get_model_name(),
                **self._get_api_kwargs(),
                **kwargs
            }

            # Make HTTP request
            response = self.client.post(
                f"{self.base_url}/embeddings",
                headers=self._get_headers(),
                json=payload
            )
            self._handle_error(response)

            results.extend(
                decode_embedding_batch(response.json(), len(batch), offset=len(results))
            )
        return results

    async def aembed(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Create embeddings for the given texts asynchronously.

        Args:
            texts: List of texts to create embeddings for.
            **kwargs: Additional arguments to pass to the embedding API.

        Returns:
            List of embeddings, one for each input text.
        """
        # Clean texts by replacing newlines with spaces
        texts = [self._clean_text(text) for text in texts]

        results: List[List[float]] = []
        for batch in self._iter_embed_batches(texts, kwargs):
            # Prepare request payload
            payload = {
                "input": batch,
                "model": self.get_model_name(),
                **self._get_api_kwargs(),
                **kwargs
            }

            # Make async HTTP request
            response = await self.async_client.post(
                f"{self.base_url}/embeddings",
                headers=self._get_headers(),
                json=payload
            )
            self._handle_error(response)

            results.extend(
                decode_embedding_batch(response.json(), len(batch), offset=len(results))
            )
        return results

    def _get_default_model(self) -> str:
        """Get the default model name."""
        return "voyage-3-large"

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return "voyage"

    def _get_models(self) -> List[Model]:
        """List all available models for this provider."""
        return [
            Model(
                id="voyage-3-large",
                owned_by="Voyage AI",
                context_window=32000,
            ),
            Model(
                id="voyage-3.5",
                owned_by="Voyage AI",
                context_window=32000,
            ),
            Model(
                id="voyage-3.5-lite",
                owned_by="Voyage AI",
                context_window=32000,
            ),
            Model(
                id="voyage-code-3",
                owned_by="Voyage AI",
                context_window=32000,
            ),
            Model(
                id="voyage-finance-2",
                owned_by="Voyage AI",
                context_window=32000,
            ),
            Model(
                id="voyage-law-2",
                owned_by="Voyage AI",
                context_window=16000,
            ),
            Model(
                id="voyage-code-2",
                owned_by="Voyage AI",
                context_window=16000,
            ),
        ]
