"""Google Vertex AI embedding model provider."""
import os
from typing import Any, ClassVar, Dict, List, Optional

import httpx

from esperanto.providers.embedding.base import EmbeddingModel, Model
from esperanto.providers.embedding.google import GoogleEmbeddingModel
from esperanto.providers.vertex_auth import (
    VertexAuthMixin,
    resolve_vertex_location,
    vertex_base_url,
)


class VertexEmbeddingModel(VertexAuthMixin, EmbeddingModel):
    """Google Vertex AI embedding model implementation."""

    # Vertex AI's :predict endpoint caps a request at 250 instances *and* 20,000
    # tokens. Since we don't count tokens, keep a conservative instance count so
    # typical inputs stay under the token ceiling (a request that was fine one
    # text at a time must not start failing once batched). Users with short texts
    # can raise it via config="embed_batch_size".
    MAX_BATCH_SIZE: ClassVar[int] = 25

    SUPPORTED_FEATURES = ["task_type", "output_dimensions"]

    def __init__(self, vertex_project: Optional[str] = None, vertex_location: Optional[str] = None, **kwargs):
        # The factory passes the caller's options in config, so read both there too.
        config = kwargs.get("config") or {}
        self.project_id = (
            vertex_project
            or config.get("vertex_project")
            or os.getenv("VERTEX_PROJECT")
            or os.getenv("GOOGLE_CLOUD_PROJECT")
        )
        self.location = resolve_vertex_location(
            vertex_location or config.get("vertex_location")
        )
        
        if not self.project_id:
            raise ValueError(
                "Google Cloud project ID not found. Please set VERTEX_PROJECT or GOOGLE_CLOUD_PROJECT environment variable."
            )
            
        super().__init__(**kwargs)
        
        # Set base URL for Vertex AI
        self.base_url = (self.base_url or vertex_base_url(self.location)).rstrip("/")
        
        # Initialize HTTP clients with configurable timeout
        self._create_http_clients()
        
        # Cache for access token (gcloud fallback)
        self._access_token: Optional[str] = None
        self._token_expiry: float = 0

        # Update config with model_name if provided
        if "model_name" in kwargs:
            self._config["model_name"] = kwargs["model_name"]

        # Resolve service-account / ADC credentials (VertexAuthMixin)
        self._load_credentials()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for Vertex AI API requests."""
        return {
            "Authorization": f"Bearer {self._get_access_token()}",
            "Content-Type": "application/json",
        }

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle HTTP error responses."""
        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Vertex AI API error: {error_message}")

    def _get_model_path(self) -> str:
        """Get the full model path for Vertex AI."""
        model_name = self.get_model_name()
        return f"projects/{self.project_id}/locations/{self.location}/publishers/google/models/{model_name}"

    def _get_api_kwargs(self) -> Dict[str, Any]:
        """Get kwargs for API calls, filtering out provider-specific args."""
        # Use base class implementation which handles filtering of unsupported features
        return super()._get_api_kwargs()

    def _build_payload(self, texts: List[str]) -> Dict[str, Any]:
        """Build the :predict payload for a single batch of texts."""
        # Vertex :predict accepts multiple instances per request.
        instances: List[Dict[str, Any]] = [{"content": text} for text in texts]

        # Vertex uses the same task type values as the Gemini API.
        task_type = GoogleEmbeddingModel.GEMINI_TASK_MAPPING.get(self.task_type)
        if task_type:
            for instance in instances:
                instance["task_type"] = task_type

        payload: Dict[str, Any] = {"instances": instances}
        if self.output_dimensions is not None:
            payload["parameters"] = {"outputDimensionality": self.output_dimensions}
        return payload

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
        model_path = self._get_model_path()

        for batch in self._iter_embed_batches(texts, kwargs):
            payload = self._build_payload(batch)

            # Make HTTP request
            response = self.client.post(
                f"{self.base_url}/{model_path}:predict",
                headers=self._get_headers(),
                json=payload
            )
            self._handle_error(response)

            response_data = response.json()
            # Predictions come back in instance order.
            for prediction in response_data["predictions"]:
                embedding = prediction["embeddings"]["values"]
                results.append([float(value) for value in embedding])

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
        model_path = self._get_model_path()
        for batch in self._iter_embed_batches(texts, kwargs):
            payload = self._build_payload(batch)

            # Make async HTTP request
            headers = await self._aget_headers()
            response = await self.async_client.post(
                f"{self.base_url}/{model_path}:predict",
                headers=headers,
                json=payload
            )
            self._handle_error(response)

            response_data = response.json()
            # Predictions come back in instance order.
            for prediction in response_data["predictions"]:
                embedding = prediction["embeddings"]["values"]
                results.append([float(value) for value in embedding])

        return results

    def _get_default_model(self) -> str:
        """Get the default model name."""
        return "text-embedding-005"

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return "vertex"

    def _get_models(self) -> List[Model]:
        """List all available models for this provider."""
        return [
            Model(
                id="text-embedding-005",
                owned_by="Google",
                context_window=3072,
            ),
            Model(
                id="textembedding-gecko",
                owned_by="Google",
                context_window=3072,
            ),
            Model(
                id="textembedding-gecko-multilingual",
                owned_by="Google",
                context_window=3072,
            ),
        ]
