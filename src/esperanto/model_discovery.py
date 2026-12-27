"""Static model discovery functions for all providers.

This module provides static discovery functions that can be used to list available
models from providers without instantiating provider classes.
"""

import hashlib
import os
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Tuple

import httpx

from esperanto.common_types import Model
from esperanto.utils import ModelCache

if TYPE_CHECKING:
    from esperanto.providers.llm.profiles import Modality, OpenAICompatibleProfile

# Global cache instance for model discovery
_model_cache = ModelCache()


def _create_cache_key(provider: str, **config) -> str:
    """Create a unique cache key for a provider configuration.

    Args:
        provider: Provider name
        **config: Configuration parameters (api_key, base_url, etc.)

    Returns:
        Unique cache key string
    """
    # Hash the API key if present (for privacy)
    config_copy = config.copy()
    if "api_key" in config_copy and config_copy["api_key"]:
        api_key_hash = hashlib.sha256(config_copy["api_key"].encode()).hexdigest()[:16]
        config_copy["api_key"] = api_key_hash

    # Create deterministic string from config
    config_str = "&".join(f"{k}={v}" for k, v in sorted(config_copy.items()) if v is not None)
    return f"{provider}:{config_str}"


def get_openai_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    organization: Optional[str] = None,
    model_type: Optional[str] = "language",
) -> List[Model]:
    """Get available models from OpenAI.

    Args:
        api_key: OpenAI API key (or OPENAI_API_KEY env var)
        base_url: Base URL for API (default: https://api.openai.com/v1)
        organization: OpenAI organization ID
        model_type: Type of models to return: 'language', 'embedding', 'speech_to_text',
                   'text_to_speech', or None for all models

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    # Get API key
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found. Provide api_key or set OPENAI_API_KEY environment variable.")

    # Set defaults
    base_url = base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"

    # Check cache
    cache_key = _create_cache_key("openai", api_key=api_key, base_url=base_url, model_type=model_type)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Prepare headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if organization:
        headers["OpenAI-Organization"] = organization

    # Make request
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers=headers,
            timeout=60.0
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"OpenAI API error: {error_message}")

        models_data = response.json()

        # Filter models based on type
        all_models = []
        for model in models_data["data"]:
            model_id = model["id"]

            # Determine if this model matches the requested type
            include = False
            if model_type is None:
                include = True
            elif model_type == "language" and model_id.startswith("gpt"):
                include = True
            elif model_type == "embedding" and model_id.startswith("text-embedding"):
                include = True
            elif model_type == "speech_to_text" and model_id.startswith("whisper"):
                include = True
            elif model_type == "text_to_speech" and (
                model_id.startswith("tts") or "realtime" in model_id.lower()
            ):
                # Realtime models are served by the `openai` TTS provider too.
                include = True

            if include:
                all_models.append(Model(
                    id=model_id,
                    owned_by=model.get("owned_by", "openai"),
                    context_window=model.get("context_window", None),
                ))

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch OpenAI models: {e}")


def get_anthropic_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from Anthropic.

    Note: Anthropic doesn't provide a models API endpoint, so this returns
    a hardcoded list of known models.

    Args:
        api_key: Anthropic API key (not used, kept for consistency)
        base_url: Base URL for API (not used, kept for consistency)

    Returns:
        List of known Anthropic models
    """
    # Check cache
    cache_key = _create_cache_key("anthropic")
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Static list of known Anthropic models (no API key needed for discovery)
    from esperanto.providers.llm.anthropic import ANTHROPIC_MODELS

    models = [
        Model(id=model_id, owned_by="anthropic", context_window=context_window)
        for model_id, context_window in ANTHROPIC_MODELS
    ]

    # Cache results
    _model_cache.set(cache_key, models)

    return models


def get_google_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from Google Gemini.

    Args:
        api_key: Google API key (or GOOGLE_API_KEY/GEMINI_API_KEY env var)
        base_url: Base URL for API (default: https://generativelanguage.googleapis.com/v1beta)

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    # Get API key
    api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Google API key not found. Provide api_key or set GOOGLE_API_KEY environment variable.")

    # Set defaults
    base_url = base_url or "https://generativelanguage.googleapis.com/v1beta"

    # Check cache
    cache_key = _create_cache_key("google", api_key=api_key, base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Make request
    try:
        all_models = []
        page_token = None

        # Google paginates /models via nextPageToken; follow every page.
        while True:
            params: Dict[str, Any] = {"key": api_key, "pageSize": 1000}
            if page_token:
                params["pageToken"] = page_token

            response = httpx.get(
                f"{base_url}/models",
                params=params,
                timeout=60.0
            )

            if response.status_code >= 400:
                try:
                    error_data = response.json()
                    error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
                except Exception:
                    error_message = f"HTTP {response.status_code}: {response.text}"
                raise RuntimeError(f"Google API error: {error_message}")

            models_data = response.json()

            # Parse models - Google returns models with "name" field like "models/gemini-1.5-pro"
            for model in models_data.get("models", []):
                model_name = model.get("name", "")
                # Extract just the model ID (remove "models/" prefix)
                model_id = model_name.split("/")[-1] if "/" in model_name else model_name

                # Only include generative models (skip embedding models here)
                if model_id and "generateContent" in model.get("supportedGenerationMethods", []):
                    all_models.append(Model(
                        id=model_id,
                        owned_by="google",
                        context_window=model.get("inputTokenLimit", None),
                    ))

            page_token = models_data.get("nextPageToken")
            if not page_token:
                break

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch Google models: {e}")


def get_mistral_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from Mistral AI.

    Args:
        api_key: Mistral API key (or MISTRAL_API_KEY env var)
        base_url: Base URL for API (default: https://api.mistral.ai/v1)

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    # Get API key
    api_key = api_key or os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("Mistral API key not found. Provide api_key or set MISTRAL_API_KEY environment variable.")

    # Set defaults
    base_url = base_url or "https://api.mistral.ai/v1"

    # Check cache
    cache_key = _create_cache_key("mistral", api_key=api_key, base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Prepare headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Make request
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers=headers,
            timeout=60.0
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data["message"]
                if not error_message:
                    raise ValueError("empty error message")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Mistral API error: {error_message}")

        models_data = response.json()

        # Parse models
        all_models = []
        for model in models_data.get("data", []):
            all_models.append(Model(
                id=model["id"],
                owned_by=model.get("owned_by", "mistral"),
                context_window=model.get("max_context_length", None),
            ))

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch Mistral models: {e}")


def get_groq_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from Groq.

    Args:
        api_key: Groq API key (or GROQ_API_KEY env var)
        base_url: Base URL for API (default: https://api.groq.com/openai/v1)

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    # Get API key
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Groq API key not found. Provide api_key or set GROQ_API_KEY environment variable.")

    # Set defaults
    base_url = base_url or "https://api.groq.com/openai/v1"

    # Check cache
    cache_key = _create_cache_key("groq", api_key=api_key, base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Prepare headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Make request
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers=headers,
            timeout=60.0
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Groq API error: {error_message}")

        models_data = response.json()

        # Parse models
        all_models = []
        for model in models_data.get("data", []):
            all_models.append(Model(
                id=model["id"],
                owned_by=model.get("owned_by", "groq"),
                context_window=model.get("context_window", None),
            ))

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch Groq models: {e}")


def get_ollama_models(
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from Ollama.

    Args:
        base_url: Base URL for API (default: http://localhost:11434)

    Returns:
        List of available models

    Raises:
        RuntimeError: If API request fails
    """
    # Set defaults
    base_url = base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"

    # Check cache
    cache_key = _create_cache_key("ollama", base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Make request
    try:
        response = httpx.get(
            f"{base_url}/api/tags",
            timeout=60.0
        )

        if response.status_code >= 400:
            raise RuntimeError(f"Ollama API error: HTTP {response.status_code}")

        models_data = response.json()

        # Parse models
        all_models = []
        for model in models_data.get("models", []):
            all_models.append(Model(
                id=model["name"],
                owned_by="ollama",
                context_window=None,  # Ollama doesn't provide this in the API
            ))

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch Ollama models: {e}")


def get_jina_models(
    api_key: Optional[str] = None,
) -> List[Model]:
    """Get available models from Jina AI.

    Note: Jina doesn't provide a models API endpoint, so this returns
    a hardcoded list of known models.

    Args:
        api_key: Jina API key (not used, kept for consistency)

    Returns:
        List of known Jina models
    """
    # Check cache
    cache_key = _create_cache_key("jina")
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Hardcoded list of known Jina models
    models = [
        # Embedding models
        Model(id="jina-embeddings-v4", owned_by="jina", context_window=8192),
        Model(id="jina-embeddings-v3", owned_by="jina", context_window=8192),
        Model(id="jina-embeddings-v2-base-en", owned_by="jina", context_window=8192),
        Model(id="jina-embeddings-v2-base-de", owned_by="jina", context_window=8192),
        Model(id="jina-embeddings-v2-base-zh", owned_by="jina", context_window=8192),
        Model(id="jina-embeddings-v2-base-code", owned_by="jina", context_window=8192),
        # Reranker models
        Model(id="jina-reranker-v2-base-multilingual", owned_by="jina", context_window=1024),
        Model(id="jina-reranker-v1-base-en", owned_by="jina", context_window=512),
        Model(id="jina-reranker-v1-turbo-en", owned_by="jina", context_window=512),
        Model(id="jina-reranker-v1-tiny-en", owned_by="jina", context_window=512),
        Model(id="jina-colbert-v2", owned_by="jina", context_window=8192),
    ]

    # Cache results
    _model_cache.set(cache_key, models)

    return models


def get_voyage_models(
    api_key: Optional[str] = None,
) -> List[Model]:
    """Get available models from Voyage AI.

    Note: Voyage doesn't provide a models API endpoint, so this returns
    a hardcoded list of known models.

    Args:
        api_key: Voyage API key (not used, kept for consistency)

    Returns:
        List of known Voyage models
    """
    # Check cache
    cache_key = _create_cache_key("voyage")
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Hardcoded list of known Voyage models
    models = [
        # Embedding models
        Model(id="voyage-3", owned_by="voyage", context_window=32000),
        Model(id="voyage-3-lite", owned_by="voyage", context_window=32000),
        Model(id="voyage-finance-2", owned_by="voyage", context_window=32000),
        Model(id="voyage-multilingual-2", owned_by="voyage", context_window=32000),
        Model(id="voyage-law-2", owned_by="voyage", context_window=16000),
        Model(id="voyage-code-2", owned_by="voyage", context_window=16000),
        Model(id="voyage-2", owned_by="voyage", context_window=16000),
        Model(id="voyage-large-2", owned_by="voyage", context_window=16000),
        Model(id="voyage-large-2-instruct", owned_by="voyage", context_window=16000),
        # Reranker models
        Model(id="rerank-2", owned_by="voyage", context_window=8000),
        Model(id="rerank-2-lite", owned_by="voyage", context_window=8000),
        Model(id="rerank-1", owned_by="voyage", context_window=8000),
    ]

    # Cache results
    _model_cache.set(cache_key, models)

    return models


def get_vertex_models(
    project_id: Optional[str] = None,
    location: Optional[str] = None,
) -> List[Model]:
    """Get available models from Google Vertex AI.

    Note: Vertex AI uses the same models as Google Gemini but accessed through
    a different endpoint. This returns the same hardcoded list.

    Args:
        project_id: Google Cloud project ID (not used for model listing)
        location: Google Cloud location (not used for model listing)

    Returns:
        List of known Vertex AI models
    """
    # Vertex uses same models as Google Gemini
    # We could call get_google_models but for now return hardcoded list
    cache_key = _create_cache_key("vertex")
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    models = [
        Model(id="gemini-1.5-pro", owned_by="google", context_window=2097152),
        Model(id="gemini-1.5-flash", owned_by="google", context_window=1048576),
        Model(id="gemini-1.0-pro", owned_by="google", context_window=32760),
        Model(id="gemini-pro", owned_by="google", context_window=32760),
        Model(id="text-embedding-004", owned_by="google", context_window=2048),
        Model(id="text-multilingual-embedding-002", owned_by="google", context_window=2048),
    ]

    _model_cache.set(cache_key, models)
    return models


def get_deepseek_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from DeepSeek.

    Args:
        api_key: DeepSeek API key (or DEEPSEEK_API_KEY env var)
        base_url: Base URL for API (default: https://api.deepseek.com/v1)

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    # Get API key
    api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DeepSeek API key not found. Provide api_key or set DEEPSEEK_API_KEY environment variable.")

    # Set defaults
    base_url = base_url or "https://api.deepseek.com/v1"

    # Check cache
    cache_key = _create_cache_key("deepseek", api_key=api_key, base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Prepare headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Make request
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers=headers,
            timeout=60.0
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"DeepSeek API error: {error_message}")

        models_data = response.json()

        # Parse models
        all_models = []
        for model in models_data.get("data", []):
            all_models.append(Model(
                id=model["id"],
                owned_by=model.get("owned_by", "deepseek"),
                context_window=model.get("context_window", None),
            ))

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch DeepSeek models: {e}")


def get_siliconflow_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from SiliconFlow.

    Args:
        api_key: SiliconFlow API key (or SILICONFLOW_API_KEY env var)
        base_url: Base URL for API (default: https://api.siliconflow.com/v1)

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        raise ValueError("SiliconFlow API key not found. Provide api_key or set SILICONFLOW_API_KEY environment variable.")

    base_url = (
        base_url or os.getenv("SILICONFLOW_BASE_URL") or "https://api.siliconflow.com/v1"
    ).rstrip("/")

    cache_key = _create_cache_key("siliconflow", api_key=api_key, base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = httpx.get(
            f"{base_url}/models",
            headers=headers,
            timeout=60.0
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"SiliconFlow API error: {error_message}")

        models_data = response.json()

        all_models = []
        for model in models_data.get("data", []):
            all_models.append(Model(
                id=model["id"],
                owned_by=model.get("owned_by") or "siliconflow",
                context_window=model.get("context_window", None),
            ))

        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch SiliconFlow models: {e}")


def _fetch_edenai_listing(
    url: str,
    headers: Dict[str, str],
    model_type: Literal["language", "embedding"],
) -> List[Model]:
    """Fetch one Eden AI listing endpoint and tag every entry with its type."""
    response = httpx.get(url, headers=headers, timeout=60.0)

    if response.status_code >= 400:
        try:
            error_data = response.json()
            error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
        except Exception:
            error_message = f"HTTP {response.status_code}: {response.text}"
        raise RuntimeError(f"Eden AI API error: {error_message}")

    return [
        Model(
            id=model["id"],
            # Eden AI reports the upstream vendor separately from the id.
            owned_by=model.get("owned_by") or "edenai",
            context_window=model.get("context_length", None),
            type=model_type,
        )
        for model in response.json().get("data", [])
    ]


def get_edenai_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_type: Optional[str] = None,
) -> List[Model]:
    """Get available models from Eden AI.

    Eden AI serves two endpoints with the same API surface and the same key:
    ``https://api.edenai.run/v3`` and ``https://api.eu.edenai.run/v3``. Each has
    its own catalog. Pass ``base_url`` or set ``EDENAI_BASE_URL`` to switch.

    Language and embedding models are listed on two separate endpoints,
    ``/models`` and ``/embeddings/models``. Both are queried unless
    ``model_type`` narrows the request, and every entry is tagged with the type
    of the listing it came from. See https://www.edenai.co/docs/v3/llms/embeddings.

    Neither listing requires authentication, so ``api_key`` is optional here,
    as it is for OpenRouter.

    Args:
        api_key: Eden AI API key (or EDENAI_API_KEY env var). Optional for
            model listing.
        base_url: Base URL for API (default: https://api.edenai.run/v3)
        model_type: Restrict discovery to 'language' or 'embedding'. None
            returns both.

    Returns:
        List of available models

    Raises:
        RuntimeError: If API request fails
    """
    # Get API key (optional for Eden AI model listing)
    api_key = api_key or os.getenv("EDENAI_API_KEY")

    # Set defaults
    base_url = (
        base_url or os.getenv("EDENAI_BASE_URL") or "https://api.edenai.run/v3"
    ).rstrip("/")

    # Check cache
    # model_type is passed through rather than coerced: _create_cache_key drops
    # a None value, so None (both listings) cannot collide with a narrowing value.
    cache_key = _create_cache_key(
        "edenai",
        api_key=api_key or "",
        base_url=base_url,
        model_type=model_type,
    )
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Prepare headers
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Make request
    try:
        all_models: List[Model] = []

        if model_type in (None, "language"):
            all_models.extend(
                _fetch_edenai_listing(f"{base_url}/models", headers, "language")
            )

        if model_type in (None, "embedding"):
            all_models.extend(
                _fetch_edenai_listing(
                    f"{base_url}/embeddings/models", headers, "embedding"
                )
            )

        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch Eden AI models: {e}")


def get_openrouter_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from OpenRouter.

    Args:
        api_key: OpenRouter API key (or OPENROUTER_API_KEY env var)
        base_url: Base URL for API (default: https://openrouter.ai/api/v1)

    Returns:
        List of available models

    Raises:
        RuntimeError: If API request fails
    """
    # Get API key (optional for OpenRouter model listing)
    api_key = api_key or os.getenv("OPENROUTER_API_KEY")

    # Set defaults
    base_url = base_url or "https://openrouter.ai/api/v1"

    # Check cache
    cache_key = _create_cache_key("openrouter", api_key=api_key or "", base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Prepare headers
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Make request
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers=headers,
            timeout=60.0
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"OpenRouter API error: {error_message}")

        models_data = response.json()

        # Parse models
        all_models = []
        for model in models_data.get("data", []):
            all_models.append(Model(
                id=model["id"],
                owned_by=model.get("owned_by", "openrouter"),
                context_window=model.get("context_length", None),
            ))

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch OpenRouter models: {e}")


def get_xai_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from xAI.

    Args:
        api_key: xAI API key (or XAI_API_KEY env var)
        base_url: Base URL for API (default: https://api.x.ai/v1)

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    # Get API key
    api_key = api_key or os.getenv("XAI_API_KEY")
    if not api_key:
        raise ValueError("xAI API key not found. Provide api_key or set XAI_API_KEY environment variable.")

    # Set defaults
    base_url = base_url or "https://api.x.ai/v1"

    # Check cache
    cache_key = _create_cache_key("xai", api_key=api_key, base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Prepare headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Make request
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers=headers,
            timeout=60.0
        )

        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"xAI API error: {error_message}")

        models_data = response.json()

        # Parse models
        all_models = []
        for model in models_data.get("data", []):
            all_models.append(Model(
                id=model["id"],
                owned_by=model.get("owned_by", "xai"),
                context_window=model.get("context_window", None),
            ))

        # Cache results
        _model_cache.set(cache_key, all_models)

        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch xAI models: {e}")


def get_perplexity_models(
    api_key: Optional[str] = None,
) -> List[Model]:
    """Get available models from Perplexity.

    Note: Perplexity doesn't provide a models API endpoint, so this returns
    a hardcoded list of known models.

    Args:
        api_key: Perplexity API key (not used, kept for consistency)

    Returns:
        List of known Perplexity models
    """
    # Check cache
    cache_key = _create_cache_key("perplexity")
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Static list of known Perplexity models (Perplexity has no models endpoint)
    from esperanto.providers.llm.perplexity import PERPLEXITY_MODELS

    models = [
        Model(id=model_id, owned_by="perplexity", context_window=context_window)
        for model_id, context_window in PERPLEXITY_MODELS
    ]

    # Cache results
    _model_cache.set(cache_key, models)

    return models


def get_azure_models(
    api_key: Optional[str] = None,
    azure_endpoint: Optional[str] = None,
    api_version: Optional[str] = None,
) -> List[Model]:
    """Get available models from Azure OpenAI.

    Note: Azure OpenAI uses deployments, not a models API. This returns
    an empty list as models are deployment-specific.

    Args:
        api_key: Azure OpenAI API key
        azure_endpoint: Azure OpenAI endpoint
        api_version: Azure API version

    Returns:
        Empty list (Azure uses deployments, not discoverable models)
    """
    # Azure doesn't have a models API - users create deployments
    # Return empty list
    return []


_OPENAI_COMPATIBLE_MODEL_TYPES = frozenset(
    {"language", "embedding", "speech_to_text", "text_to_speech"}
)
_TTS_TOKEN_RE = re.compile(r"(^|[-_/.])tts($|[-_/.0-9])")
# OpenAI's own chat families. "gpt", "chat" and "instruct" alone prove nothing:
# GPT-SoVITS and ChatTTS speak, and e5-mistral-7b-instruct makes embeddings.
_GPT_CHAT_RE = re.compile(r"(^|/)(chat)?gpt-(\d|oss)")


def _infer_openai_compatible_model_type(model_id: str) -> Optional[str]:
    """Infer modality only when a model ID unmistakably names one, else None.

    Returning None for unfamiliar or multimodal names ensures ``model_type``
    filtering in OpenAI-compatible discovery never hides models simply because
    their ID does not follow single-modality OpenAI naming conventions (e.g.
    ``glm-5.2``, ``qwen-plus``, ``nova-3``, ``deepgram_aura_2``, ``bge-m3``,
    ``gpt-realtime-2.1-mini``, ``gpt-4o-audio-preview``).
    """
    lower_id = model_id.lower()
    if "embedding" in lower_id:
        return "embedding"
    if "whisper" in lower_id or "transcribe" in lower_id:
        return "speech_to_text"
    if _TTS_TOKEN_RE.search(lower_id):
        return "text_to_speech"
    if "realtime" in lower_id or "audio" in lower_id:
        return None
    if _GPT_CHAT_RE.search(lower_id):
        return "language"
    return None


def _fetch_openai_compatible_listing(
    url: str, api_key: Optional[str], params: Optional[Dict[str, str]] = None
) -> Any:
    """Request a listing and return its ``data``."""
    headers = {
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        response = httpx.get(url, headers=headers, params=params, timeout=60.0)
    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch OpenAI-compatible models: {e}")

    if response.status_code >= 400:
        try:
            error_data = response.json()
            error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
        except Exception:
            error_message = f"HTTP {response.status_code}: {response.text}"
        raise RuntimeError(f"OpenAI-compatible API error: {error_message}")

    try:
        models_data = response.json()
    except ValueError as e:
        raise RuntimeError("OpenAI-compatible API error: the response is not JSON") from e
    if not isinstance(models_data, dict):
        raise RuntimeError(
            "OpenAI-compatible API error: expected JSON object from /models endpoint"
        )
    return models_data.get("data")


def _parse_openai_compatible_models(rows: Any) -> List[Model]:
    """Read the rows of a listing. Some servers send null when they have no model."""
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise RuntimeError(
            "OpenAI-compatible API error: expected a list of models, "
            f"got {type(rows).__name__}"
        )

    models = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        model_id = row.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue

        # OpenRouter and PPQ say context_length, Novita says context_size.
        context_window = row.get("context_window")
        for key in ("context_length", "context_size"):
            if context_window is None:
                context_window = row.get(key)

        models.append(Model(
            id=model_id,
            owned_by=row.get("owned_by") or "unknown",
            context_window=context_window,
        ))
    return models


def get_openai_compatible_models(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model_type: Optional[str] = None,
) -> List[Model]:
    """Get available models from OpenAI-compatible endpoints.

    This function attempts to fetch models from providers that implement the
    OpenAI API specification (e.g., LM Studio, vLLM, custom endpoints).

    Args:
        base_url: Base URL for the API endpoint (required)
        api_key: API key if required by the endpoint
        model_type: Type of models to return (optional filtering)

    Returns:
        List of available models

    Raises:
        ValueError: If base_url is not provided
        RuntimeError: If API request fails
    """
    base_url = (base_url or "").strip().rstrip("/")
    if not base_url:
        raise ValueError(
            "base_url is required for OpenAI-compatible model discovery. "
            "Provide the base URL of your OpenAI-compatible endpoint "
            "(e.g., 'http://localhost:1234/v1' for LM Studio)."
        )

    api_key = (api_key or "").strip() or None

    effective_model_type = (
        model_type if model_type in _OPENAI_COMPATIBLE_MODEL_TYPES else None
    )

    # Check cache
    cache_key = _create_cache_key(
        "openai-compatible",
        api_key=api_key,
        base_url=base_url,
        model_type=effective_model_type,
    )
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    all_models = _parse_openai_compatible_models(
        _fetch_openai_compatible_listing(f"{base_url}/models", api_key)
    )

    # Exclude only models whose ID unmistakably matches a *different* modality;
    # unfamiliar names always pass through.
    if effective_model_type is not None:
        all_models = [
            model
            for model in all_models
            if _infer_openai_compatible_model_type(model.id) in (None, effective_model_type)
        ]

    # Cache results
    _model_cache.set(cache_key, all_models)

    return all_models


def _resolve_profile_listing(
    profile: "OpenAICompatibleProfile",
    api_key: Optional[str],
    base_url: Optional[str],
    model_type: Optional[str],
) -> Tuple[Optional[str], str]:
    """Check ``model_type`` against the profile and return its API key and base URL."""
    display = profile.display_name or profile.name
    if model_type is not None and model_type not in profile.capabilities:
        from esperanto.common_types import ProviderCapabilityError

        raise ProviderCapabilityError(
            f"Provider '{profile.name}' ({display}) does not support {model_type}. "
            f"Declared capabilities: {sorted(profile.capabilities)}."
        )

    explicit_key = (api_key or "").strip()
    env_key = (os.getenv(profile.api_key_env) or "").strip() if profile.api_key_env else ""
    resolved_api_key: Optional[str] = explicit_key or env_key or None
    if not resolved_api_key and profile.requires_api_key:
        raise ValueError(
            f"{display} API key not found. Provide api_key or set "
            f"{profile.api_key_env} environment variable."
        )

    explicit_url = (base_url or "").strip()
    env_url = (os.getenv(profile.base_url_env) or "").strip() if profile.base_url_env else ""
    profile_url = (profile.base_url or "").strip()
    resolved_base_url = (explicit_url or env_url or profile_url).rstrip("/")
    if not resolved_base_url:
        raise ValueError(
            f"{display} base URL not found. Provide base_url or configure the profile."
        )
    return resolved_api_key, resolved_base_url


def get_profile_models(
    profile: "OpenAICompatibleProfile",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_type: Optional[str] = None,
) -> List[Model]:
    """Get available models for an OpenAI-compatible provider profile.

    Resolves credentials and endpoint URL from explicit arguments, profile
    environment variables, and profile defaults, then queries the endpoint via
    ``get_openai_compatible_models()`` and applies the profile's
    ``model_prefix_filter`` and ``owned_by``.

    Args:
        profile: Registered built-in or user ``OpenAICompatibleProfile``
        api_key: Optional API key override (falls back to ``profile.api_key_env``)
        base_url: Optional base URL override (falls back to ``profile.base_url_env``
            then ``profile.base_url``)
        model_type: Optional modality filter forwarded to
            ``get_openai_compatible_models()``. Excludes only models whose ID
            unmistakably belongs to another modality; unfamiliar names are kept.

    Returns:
        List of available models

    Raises:
        ProviderCapabilityError: If ``model_type`` is not declared in
            ``profile.capabilities``
        ValueError: If a required API key or base URL is missing
        RuntimeError: If the API request fails
    """
    resolved_api_key, resolved_base_url = _resolve_profile_listing(
        profile, api_key, base_url, model_type
    )
    discovered = get_openai_compatible_models(
        base_url=resolved_base_url,
        api_key=resolved_api_key,
        model_type=model_type,
    )

    if profile.model_prefix_filter:
        prefix = profile.model_prefix_filter
        discovered = [m for m in discovered if m.id.startswith(prefix)]

    return [
        Model(
            id=m.id,
            owned_by=profile.owned_by or (m.owned_by if m.owned_by != "unknown" else profile.name),
            context_window=m.context_window,
            type=m.type,
        )
        for m in discovered
    ]


def get_ppq_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_type: Optional[str] = None,
) -> List[Model]:
    """Get available models from PayPerQ.

    ``/models`` lists only chat models unless ``type`` says otherwise. The speech
    models come from ``/audio/models``: ``/models?type=audio`` mixes both
    directions with music and realtime models, and leaves out most of the IDs the
    speech endpoints accept. See https://ppq.ai/llms.txt.

    Args:
        api_key: PayPerQ API key (or PPQ_API_KEY env var)
        base_url: Base URL for API (or PPQ_BASE_URL env var, default:
            https://api.ppq.ai/v1)
        model_type: Restrict discovery to one type. None returns every type the
            profile declares.

    Returns:
        List of available models, each with its type

    Raises:
        ProviderCapabilityError: If the profile does not declare ``model_type``
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    from esperanto.providers.llm.profiles import BUILTIN_PROFILES

    profile = BUILTIN_PROFILES["ppq"]
    api_key, base_url = _resolve_profile_listing(profile, api_key, base_url, model_type)

    cache_key = _create_cache_key(
        "ppq", api_key=api_key, base_url=base_url, model_type=model_type
    )
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    listings: Dict["Modality", Any] = {}
    if model_type in (None, "language"):
        listings["language"] = _fetch_openai_compatible_listing(f"{base_url}/models", api_key)
    if model_type in (None, "embedding"):
        listings["embedding"] = _fetch_openai_compatible_listing(
            f"{base_url}/models", api_key, {"type": "embedding"}
        )
    if model_type in (None, "speech_to_text", "text_to_speech"):
        audio = _fetch_openai_compatible_listing(f"{base_url}/audio/models", api_key)
        if not isinstance(audio, dict):
            raise RuntimeError(
                "PayPerQ API error: expected an object from /audio/models, "
                f"got {type(audio).__name__}"
            )
        if model_type != "text_to_speech":
            listings["speech_to_text"] = audio.get("stt")
        if model_type != "speech_to_text":
            listings["text_to_speech"] = audio.get("tts")

    all_models = [
        Model(
            id=model.id,
            owned_by=profile.owned_by or profile.name,
            context_window=model.context_window,
            type=listed_type,
        )
        for listed_type, rows in listings.items()
        for model in _parse_openai_compatible_models(rows)
    ]

    _model_cache.set(cache_key, all_models)

    return all_models


_MINIMAX_CONTEXT_WINDOWS = {
    "MiniMax-M4": 1_000_000,
    "MiniMax-M4-Highspeed": 1_000_000,
    "MiniMax-M3.1-Flash": 1_000_000,
    "MiniMax-M3": 1_000_000,
    "MiniMax-M2.7": 204_800,
    "MiniMax-M2.7-highspeed": 204_800,
    "MiniMax-M2.5": 204_800,
    "MiniMax-M2.5-highspeed": 204_800,
    "MiniMax-M2.1": 204_800,
    "MiniMax-M2.1-highspeed": 204_800,
    "MiniMax-M2": 204_800,
}
# MiniMax writes "-Highspeed" for M4 and "-highspeed" for older models; look
# model IDs up case-insensitively so either casing is found.
_MINIMAX_CONTEXT_WINDOWS_BY_LOWER_ID = {
    model_id.lower(): window for model_id, window in _MINIMAX_CONTEXT_WINDOWS.items()
}


def get_minimax_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_type: Optional[str] = None,
) -> List[Model]:
    """Discover current MiniMax language models and known TTS models."""
    models: List[Model] = []
    if model_type in (None, "language"):
        api_key = api_key or os.getenv("MINIMAX_API_KEY")
        if not api_key:
            raise ValueError(
                "MiniMax API key not found. Provide api_key or set MINIMAX_API_KEY "
                "environment variable."
            )
        resolved_base_url = (
            base_url
            or os.getenv("MINIMAX_BASE_URL")
            or "https://api.minimax.io/v1"
        ).rstrip("/")
        discovered = get_openai_compatible_models(
            base_url=resolved_base_url,
            api_key=api_key,
        )
        models.extend(
            Model(
                id=model.id,
                owned_by="MiniMax",
                context_window=_MINIMAX_CONTEXT_WINDOWS_BY_LOWER_ID.get(
                    model.id.lower(), model.context_window
                ),
                type="language",
            )
            for model in discovered
        )

    if model_type in (None, "text_to_speech"):
        from esperanto.providers.tts.minimax import MINIMAX_TTS_MODELS

        models.extend(
            Model(
                id=model_id,
                owned_by="MiniMax",
                context_window=None,
                type="text_to_speech",
            )
            for model_id in MINIMAX_TTS_MODELS
        )

    return models


def get_transformers_models(
    cache_dir: Optional[str] = None,
) -> List[Model]:
    """Get available local Transformers models.

    Note: This would require scanning the local cache directory for downloaded
    models. For now, returns an empty list.

    Args:
        cache_dir: Optional cache directory to scan

    Returns:
        List of locally available models (currently empty)
    """
    # Would need to scan cache directory and detect model types
    # This is complex and provider-specific, so return empty list for now
    return []


def get_deepgram_models(
    api_key: Optional[str] = None,
) -> List[Model]:
    """Get available models from Deepgram TTS.

    Deepgram does not expose a /models endpoint for the Aura voice family, so
    this returns the static catalog maintained in the provider module. Each
    voice id is also a model id (e.g. "aura-2-thalia-en").

    Args:
        api_key: Deepgram API key (not used, kept for registry signature
            consistency with other discovery functions).

    Returns:
        List of known Deepgram TTS models.
    """
    cache_key = _create_cache_key("deepgram")
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    # Lazy import to avoid a model_discovery <-> providers circular import.
    from esperanto.providers.tts.deepgram import DEEPGRAM_VOICES

    models = [
        Model(id=voice_id, owned_by="deepgram", context_window=None)
        for voice_id in DEEPGRAM_VOICES
    ]
    _model_cache.set(cache_key, models)
    return models


def get_cohere_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> List[Model]:
    """Get available models from Cohere.

    Covers all Cohere capabilities (chat, embed, rerank) via the /v1/models
    endpoint. The ``endpoints`` array on each model is used to tag its Esperanto
    type.

    Args:
        api_key: Cohere API key (or COHERE_API_KEY env var)
        base_url: Base URL for API (default: https://api.cohere.com)

    Returns:
        List of available models

    Raises:
        ValueError: If API key is not provided
        RuntimeError: If API request fails
    """
    api_key = api_key or os.getenv("COHERE_API_KEY")
    if not api_key:
        raise ValueError(
            "Cohere API key not found. Provide api_key or set COHERE_API_KEY environment variable."
        )

    base_url = (base_url or "https://api.cohere.com").rstrip("/")

    cache_key = _create_cache_key("cohere", api_key=api_key, base_url=base_url)
    cached_models = _model_cache.get(cache_key)
    if cached_models is not None:
        return cached_models

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Map a Cohere model's supported endpoints to an Esperanto model type.
    endpoint_to_type: Dict[
        str, Literal["language", "embedding", "text_to_speech", "speech_to_text", "reranker"]
    ] = {
        "chat": "language",
        "embed": "embedding",
        "rerank": "reranker",
        "generate": "language",
        "classify": "language",
    }

    try:
        all_models = []
        page_token = None

        # Cohere paginates /v1/models via next_page_token; follow every page.
        while True:
            params: Dict[str, Any] = {"page_size": 1000}
            if page_token:
                params["page_token"] = page_token

            response = httpx.get(
                f"{base_url}/v1/models",
                headers=headers,
                params=params,
                timeout=60.0,
            )

            if response.status_code >= 400:
                try:
                    error_data = response.json()
                    error_message = error_data.get("message", f"HTTP {response.status_code}")
                except Exception:
                    error_message = f"HTTP {response.status_code}: {response.text}"
                raise RuntimeError(f"Cohere API error: {error_message}")

            models_data = response.json()

            for model in models_data.get("models", []):
                model_id = model.get("name")
                if not model_id:
                    continue
                model_type = None
                for endpoint in model.get("endpoints", []):
                    if endpoint in endpoint_to_type:
                        model_type = endpoint_to_type[endpoint]
                        break
                all_models.append(
                    Model(
                        id=model_id,
                        owned_by="cohere",
                        context_window=model.get("context_length"),
                        type=model_type,
                    )
                )

            page_token = models_data.get("next_page_token")
            if not page_token:
                break

        _model_cache.set(cache_key, all_models)
        return all_models

    except httpx.HTTPError as e:
        raise RuntimeError(f"Failed to fetch Cohere models: {e}")


# Provider registry mapping provider names to discovery functions
PROVIDER_MODELS_REGISTRY: Dict[str, Callable[..., List[Model]]] = {
    "openai": get_openai_models,
    "openai-compatible": get_openai_compatible_models,
    "anthropic": get_anthropic_models,
    "google": get_google_models,
    "vertex": get_vertex_models,
    "mistral": get_mistral_models,
    "groq": get_groq_models,
    "deepseek": get_deepseek_models,
    "siliconflow": get_siliconflow_models,
    "edenai": get_edenai_models,
    "ppq": get_ppq_models,
    "ollama": get_ollama_models,
    "openrouter": get_openrouter_models,
    "xai": get_xai_models,
    "perplexity": get_perplexity_models,
    "jina": get_jina_models,
    "voyage": get_voyage_models,
    "azure": get_azure_models,
    "transformers": get_transformers_models,
    "deepgram": get_deepgram_models,
    "cohere": get_cohere_models,
    "minimax": get_minimax_models,
}
