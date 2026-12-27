#!/usr/bin/env python3
"""Tests for static model discovery functionality."""

import hashlib
import os
import secrets
from unittest.mock import MagicMock, patch

import httpx
import pytest

from esperanto import AIFactory
from esperanto.common_types import Model
from esperanto.model_discovery import (
    PROVIDER_MODELS_REGISTRY,
    _create_cache_key,
    _model_cache,
    get_anthropic_models,
    get_cohere_models,
    get_edenai_models,
    get_google_models,
    get_minimax_models,
    get_openai_compatible_models,
    get_openai_models,
    get_siliconflow_models,
    get_vertex_models,
)
from esperanto.providers.llm.profiles import BUILTIN_PROFILES


class TestCacheKeyCreation:
    """Test cache key generation."""

    def test_create_cache_key_simple(self):
        """Test cache key creation with simple params."""
        key = _create_cache_key("openai", base_url="https://api.openai.com")
        assert key == "openai:base_url=https://api.openai.com"

    def test_create_cache_key_with_api_key(self):
        """Test that API keys are hashed in cache keys."""
        key = _create_cache_key("openai", api_key="sk-test123")

        # API key should be hashed
        expected_hash = hashlib.sha256("sk-test123".encode()).hexdigest()[:16]
        assert f"api_key={expected_hash}" in key
        assert "sk-test123" not in key

    def test_create_cache_key_sorted(self):
        """Test that cache keys are deterministic (sorted)."""
        key1 = _create_cache_key("openai", base_url="url", api_key="key", organization="org")
        key2 = _create_cache_key("openai", organization="org", api_key="key", base_url="url")

        assert key1 == key2

    def test_create_cache_key_ignores_none(self):
        """Test that None values are excluded from cache key."""
        key = _create_cache_key("openai", base_url="url", api_key=None)
        assert "api_key" not in key
        assert "base_url=url" in key


class TestOpenAIDiscovery:
    """Test OpenAI model discovery."""

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_success(self, mock_get):
        """Test successful OpenAI model discovery."""
        # Mock response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "gpt-4", "owned_by": "openai"},
                {"id": "gpt-3.5-turbo", "owned_by": "openai"},
                {"id": "text-embedding-3-small", "owned_by": "openai"},
            ]
        }
        mock_get.return_value = mock_response

        # Test
        models = get_openai_models(api_key="test-key", model_type="language")

        # Should only return language models
        assert len(models) == 2
        assert all(m.id.startswith("gpt") for m in models)
        assert all(isinstance(m, Model) for m in models)

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_all_types(self, mock_get):
        """Test OpenAI discovery returns all types when model_type=None."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "gpt-4", "owned_by": "openai"},
                {"id": "text-embedding-3-small", "owned_by": "openai"},
                {"id": "whisper-1", "owned_by": "openai"},
                {"id": "tts-1", "owned_by": "openai"},
            ]
        }
        mock_get.return_value = mock_response

        models = get_openai_models(api_key="test-key", model_type=None)

        assert len(models) == 4

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_tts_models_include_realtime(self, mock_get):
        """Realtime models are served by the `openai` TTS provider (#365)."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "gpt-4", "owned_by": "openai"},
                {"id": "tts-1", "owned_by": "openai"},
                {"id": "gpt-realtime-2.1-mini", "owned_by": "openai"},
            ]
        }
        mock_get.return_value = mock_response

        models = get_openai_models(api_key="test-key", model_type="text_to_speech")

        assert [m.id for m in models] == ["tts-1", "gpt-realtime-2.1-mini"]

    def test_get_openai_models_no_api_key(self):
        """Test that ValueError is raised when API key is missing."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="OpenAI API key not found"):
                get_openai_models()

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_api_error(self, mock_get):
        """Test that API errors are properly handled."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.json.return_value = {
            "error": {"message": "Invalid API key"}
        }
        mock_get.return_value = mock_response

        with pytest.raises(RuntimeError, match="OpenAI API error"):
            get_openai_models(api_key="bad-key")

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_caching(self, mock_get):
        """Test that results are cached."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "gpt-4", "owned_by": "openai"}]
        }
        mock_get.return_value = mock_response

        # Clear cache first
        _model_cache.clear()

        # First call
        models1 = get_openai_models(api_key="test-key", model_type="language")

        # Second call should use cache
        models2 = get_openai_models(api_key="test-key", model_type="language")

        # Should only make one HTTP request
        assert mock_get.call_count == 1
        assert models1 == models2

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_with_env_var(self, mock_get):
        """Test that OpenAI API key can come from environment."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}):
            get_openai_models()

            # Verify API key was used
            call_args = mock_get.call_args
            assert call_args.kwargs["headers"]["Authorization"] == "Bearer env-key"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_custom_base_url_param(self, mock_get):
        """Test that explicit base_url param overrides the default."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        _model_cache.clear()
        get_openai_models(api_key="test-key", base_url="https://my-litellm.example.com/v1")

        call_args = mock_get.call_args
        assert call_args.args[0] == "https://my-litellm.example.com/v1/models"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_base_url_from_env(self, mock_get):
        """Test that OPENAI_BASE_URL env var is used when no explicit base_url given."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        _model_cache.clear()
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://env-proxy.example.com/v1", "OPENAI_API_KEY": "test-key"}):
            get_openai_models()

        call_args = mock_get.call_args
        assert call_args.args[0] == "https://env-proxy.example.com/v1/models"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_models_param_overrides_env(self, mock_get):
        """Test that explicit base_url param takes precedence over OPENAI_BASE_URL env var."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        _model_cache.clear()
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://env-proxy.example.com/v1"}):
            get_openai_models(api_key="test-key", base_url="https://my-litellm.example.com/v1")

        call_args = mock_get.call_args
        assert call_args.args[0] == "https://my-litellm.example.com/v1/models"


class TestAnthropicDiscovery:
    """Test Anthropic model discovery."""

    def test_get_anthropic_models(self):
        """Test Anthropic model discovery returns hardcoded list."""
        models = get_anthropic_models()

        assert len(models) > 0
        assert all(isinstance(m, Model) for m in models)
        assert all(m.owned_by == "anthropic" for m in models)
        assert any("claude" in m.id for m in models)
        # Anthropic has withdrawn the entire claude-3 family — discovery must
        # not recommend models that can no longer be called.
        assert not any(m.id.startswith("claude-3") for m in models)

    def test_get_anthropic_models_context_windows(self):
        """Context windows match Anthropic's Models API (max_input_tokens)."""
        _model_cache.clear()
        windows = {m.id: m.context_window for m in get_anthropic_models()}

        assert windows == {
            "claude-opus-5-6": 1_000_000,
            "claude-sonnet-5-6": 1_000_000,
            "claude-fable-5-2": 1_000_000,
            "claude-opus-5-5": 1_000_000,
            "claude-sonnet-5-5": 1_000_000,
            "claude-haiku-5-5": 1_000_000,
            "claude-fable-5-1": 1_000_000,
            "claude-opus-5": 1_000_000,
            "claude-sonnet-5": 1_000_000,
            "claude-opus-4-5-20251101": 200_000,
            "claude-haiku-4-5-20251001": 200_000,
        }

    def test_get_anthropic_models_matches_provider_fallback(self):
        """Static discovery and the provider's offline fallback list the same models."""
        from unittest.mock import Mock

        from esperanto.providers.llm.anthropic import AnthropicLanguageModel

        provider = AnthropicLanguageModel(api_key="test-key")
        provider.client = Mock()
        provider.client.get.side_effect = Exception("no network")

        _model_cache.clear()
        discovered = [(m.id, m.context_window) for m in get_anthropic_models()]
        fallback = [(m.id, m.context_window) for m in provider._get_models()]

        assert discovered == fallback

    def test_get_anthropic_models_caching(self):
        """Test that Anthropic models are cached."""
        _model_cache.clear()

        models1 = get_anthropic_models()
        models2 = get_anthropic_models()

        # Reuse frozen models, but never share the caller's mutable list.
        assert models1 == models2
        assert models1 is not models2
        assert models1[0] is models2[0]


GEMINI_WINDOWS = {"gemini-3.8-flash": 1_048_576, "gemini-3.5-flash-lite": 1_048_576}


class TestStaticGeminiLists:
    """The three hardcoded Gemini lists name the same current models."""

    def test_vertex_discovery(self):
        _model_cache.clear()
        windows = {m.id: m.context_window for m in get_vertex_models()}
        assert windows == {
            **GEMINI_WINDOWS,
            "text-embedding-004": 2048,
            "text-multilingual-embedding-002": 2048,
        }

    def test_vertex_provider(self):
        with patch("esperanto.providers.llm.vertex.VertexLanguageModel._load_credentials"):
            model = AIFactory.create_language(
                "vertex", "gemini-3.8-flash", config={"vertex_project": "p"}
            )
        assert {m.id: m.context_window for m in model._get_models()} == GEMINI_WINDOWS

    def test_google_provider_when_the_listing_fails(self):
        model = AIFactory.create_language(
            "google", "gemini-3.8-flash", config={"api_key": "test-key"}
        )
        model.client = httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(500, json={}))
        )
        assert {m.id: m.context_window for m in model._get_models()} == GEMINI_WINDOWS


class TestGoogleDiscovery:
    """Test Google/Gemini model discovery."""

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_google_models_success(self, mock_get):
        """Test successful Google model discovery."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [
                {
                    "name": "models/gemini-pro",
                    "supportedGenerationMethods": ["generateContent"],
                },
                {
                    "name": "models/gemini-pro-vision",
                    "supportedGenerationMethods": ["generateContent"],
                },
            ]
        }
        mock_get.return_value = mock_response

        models = get_google_models(api_key="test-key")

        assert len(models) == 2
        assert all(isinstance(m, Model) for m in models)
        assert models[0].id == "gemini-pro"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_google_models_paginates(self, mock_get):
        """Test that all pages are followed via nextPageToken."""
        _model_cache.clear()
        page1 = MagicMock()
        page1.status_code = 200
        page1.json.return_value = {
            "models": [
                {
                    "name": "models/gemini-2.5-flash",
                    "supportedGenerationMethods": ["generateContent"],
                },
            ],
            "nextPageToken": "tok2",
        }
        page2 = MagicMock()
        page2.status_code = 200
        page2.json.return_value = {
            "models": [
                {
                    "name": "models/gemini-3.8-flash",
                    "supportedGenerationMethods": ["generateContent"],
                },
            ],
        }
        mock_get.side_effect = [page1, page2]

        models = get_google_models(api_key="test-key")

        assert [m.id for m in models] == ["gemini-2.5-flash", "gemini-3.8-flash"]
        first, second = (call.kwargs["params"] for call in mock_get.call_args_list)
        assert "pageToken" not in first
        assert second["pageToken"] == "tok2"
        assert first["pageSize"] == second["pageSize"] == 1000
        assert second["key"] == "test-key"

    def test_get_google_models_no_api_key(self):
        """Test that ValueError is raised when API key is missing."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Google API key not found"):
                get_google_models()


class TestCohereDiscovery:
    """Test Cohere model discovery."""

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_cohere_models_success(self, mock_get):
        """Test successful Cohere model discovery with endpoint-based typing."""
        _model_cache.clear()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [
                {"name": "command-a-03-2025", "endpoints": ["chat"], "context_length": 256000},
                {"name": "embed-v4.0", "endpoints": ["embed"]},
                {"name": "rerank-v4.0-pro", "endpoints": ["rerank"]},
            ]
        }
        mock_get.return_value = mock_response

        models = get_cohere_models(api_key="test-key")

        assert len(models) == 3
        assert all(isinstance(m, Model) for m in models)
        by_id = {m.id: m for m in models}
        assert by_id["command-a-03-2025"].type == "language"
        assert by_id["embed-v4.0"].type == "embedding"
        assert by_id["rerank-v4.0-pro"].type == "reranker"

    def test_get_cohere_models_no_api_key(self):
        """Test that ValueError is raised when API key is missing."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Cohere API key not found"):
                get_cohere_models()

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_cohere_models_with_env_var(self, mock_get):
        """Test that the Cohere API key from the environment reaches the request."""
        _model_cache.clear()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": []}
        mock_get.return_value = mock_response

        with patch.dict(os.environ, {"COHERE_API_KEY": "env-key"}):
            get_cohere_models()

        headers = mock_get.call_args.kwargs["headers"]
        assert headers["Authorization"] == "Bearer env-key"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_cohere_models_paginates(self, mock_get):
        """Test that all pages are followed via next_page_token."""
        _model_cache.clear()
        page1 = MagicMock()
        page1.status_code = 200
        page1.json.return_value = {
            "models": [{"name": "command-a-03-2025", "endpoints": ["chat"]}],
            "next_page_token": "tok2",
        }
        page2 = MagicMock()
        page2.status_code = 200
        page2.json.return_value = {
            "models": [{"name": "embed-v4.0", "endpoints": ["embed"]}],
        }
        mock_get.side_effect = [page1, page2]

        models = get_cohere_models(api_key="test-key")

        assert mock_get.call_count == 2
        assert {m.id for m in models} == {"command-a-03-2025", "embed-v4.0"}
        # Second call carries the page token from the first response.
        assert mock_get.call_args_list[1].kwargs["params"]["page_token"] == "tok2"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_google_models_with_env_var(self, mock_get):
        """Test that Google API key can come from environment."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": []}
        mock_get.return_value = mock_response

        with patch.dict(os.environ, {"GOOGLE_API_KEY": "env-key"}):
            get_google_models()

            # Verify API key was used in query params
            call_args = mock_get.call_args
            assert call_args.kwargs.get("params", {}).get("key") == "env-key"


class TestOpenAICompatibleDiscovery:
    """Test OpenAI-compatible model discovery."""

    def test_get_openai_compatible_models_no_base_url(self):
        """Test that ValueError is raised when base_url is missing."""
        with pytest.raises(ValueError, match="base_url is required"):
            get_openai_compatible_models()

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_compatible_models_success(self, mock_get):
        """Test successful OpenAI-compatible model discovery."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "local-model-1", "owned_by": "local"},
                {"id": "local-model-2", "owned_by": "local"},
            ]
        }
        mock_get.return_value = mock_response

        models = get_openai_compatible_models(base_url="http://localhost:1234/v1")

        assert len(models) == 2
        assert all(isinstance(m, Model) for m in models)
        assert models[0].id == "local-model-1"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_compatible_models_with_type_filter(self, mock_get):
        """Test OpenAI-compatible discovery with type filtering."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "llama-chat", "owned_by": "meta"},
                {"id": "text-embedding-local", "owned_by": "local"},
            ]
        }
        mock_get.return_value = mock_response

        # Filter for language models
        models = get_openai_compatible_models(
            base_url="http://localhost:1234/v1",
            model_type="language"
        )

        assert len(models) == 1
        assert "chat" in models[0].id.lower()

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_compatible_models_with_api_key(self, mock_get):
        """Test that API key is included in headers."""
        _model_cache.clear()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        get_openai_compatible_models(
            base_url="http://localhost:1234/v1",
            api_key="test-key"
        )

        # Check that the API was called with Authorization header
        mock_get.assert_called_once()
        call_kwargs = mock_get.call_args.kwargs
        assert "headers" in call_kwargs
        assert call_kwargs["headers"]["Authorization"] == "Bearer test-key"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_openai_compatible_models_strips_trailing_slash(self, mock_get):
        """Test that trailing slash is stripped from base_url."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        get_openai_compatible_models(base_url="http://localhost:1234/v1/")

        call_args = mock_get.call_args
        assert call_args.args[0] == "http://localhost:1234/v1/models"


class TestEdenAIDiscovery:
    """Test Eden AI model discovery."""

    @pytest.fixture(autouse=True)
    def isolate_edenai_env(self):
        """Keep EDENAI_* out of the tests that assert the default base URL.

        A developer with EDENAI_BASE_URL set to the EU endpoint would otherwise
        see the default-URL assertions fail. Tests that exercise an override
        set the variable themselves inside a patch.dict block.
        """
        _model_cache.clear()
        with patch.dict(
            os.environ,
            {k: v for k, v in os.environ.items() if not k.startswith("EDENAI_")},
            clear=True,
        ):
            yield
        _model_cache.clear()

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_success(self, mock_get):
        """Test successful Eden AI model discovery."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "object": "list",
            "data": [
                {
                    "id": "gpt-5.5",
                    "owned_by": "openai",
                    "context_length": 400000,
                },
                {
                    "id": "mistral-large-latest",
                    "owned_by": "mistral",
                    "context_length": 131072,
                },
            ],
        }
        mock_get.return_value = mock_response

        models = get_edenai_models(api_key="test-key", model_type="language")

        assert len(models) == 2
        assert all(isinstance(m, Model) for m in models)
        assert models[0].id == "gpt-5.5"
        assert models[0].owned_by == "openai"
        assert models[0].context_window == 400000
        assert models[0].type == "language"
        assert mock_get.call_args.args[0] == "https://api.edenai.run/v3/models"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_queries_both_listings(self, mock_get):
        """Language and embedding models live on two separate endpoints.

        text-embedding-3-small is absent from /v3/models and present on
        /v3/embeddings/models, so a single call to the former cannot discover
        the advertised default embedding model.
        """
        language_response = MagicMock()
        language_response.status_code = 200
        language_response.json.return_value = {
            "data": [
                {
                    "id": "gpt-5.5",
                    "owned_by": "openai",
                    "context_length": 400000,
                }
            ]
        }
        embedding_response = MagicMock()
        embedding_response.status_code = 200
        embedding_response.json.return_value = {
            "data": [
                {
                    "id": "text-embedding-3-small",
                    "owned_by": "openai",
                }
            ]
        }
        mock_get.side_effect = [language_response, embedding_response]

        models = get_edenai_models(api_key="test-key")

        assert [call.args[0] for call in mock_get.call_args_list] == [
            "https://api.edenai.run/v3/models",
            "https://api.edenai.run/v3/embeddings/models",
        ]
        assert {m.id: m.type for m in models} == {
            "gpt-5.5": "language",
            "text-embedding-3-small": "embedding",
        }

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_embedding_only(self, mock_get):
        """model_type='embedding' hits the embeddings listing and nothing else."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "text-embedding-3-small", "owned_by": "openai"}]
        }
        mock_get.return_value = mock_response

        models = get_edenai_models(api_key="test-key", model_type="embedding")

        assert mock_get.call_count == 1
        assert (
            mock_get.call_args.args[0]
            == "https://api.edenai.run/v3/embeddings/models"
        )
        assert models[0].type == "embedding"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_without_api_key(self, mock_get):
        """The Eden AI model listings are public, so no key is required."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        models = get_edenai_models()

        assert models == []
        assert "Authorization" not in mock_get.call_args.kwargs["headers"]

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_eu_base_url_param(self, mock_get):
        """Test that explicit base_url can target the EU endpoint."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        get_edenai_models(
            api_key="test-key",
            base_url="https://api.eu.edenai.run/v3",
        )

        assert [call.args[0] for call in mock_get.call_args_list] == [
            "https://api.eu.edenai.run/v3/models",
            "https://api.eu.edenai.run/v3/embeddings/models",
        ]

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_eu_base_url_env(self, mock_get):
        """EDENAI_BASE_URL switches both listings to the EU endpoint."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        with patch.dict(
            os.environ, {"EDENAI_BASE_URL": "https://api.eu.edenai.run/v3"}
        ):
            get_edenai_models(api_key="test-key")

        assert [call.args[0] for call in mock_get.call_args_list] == [
            "https://api.eu.edenai.run/v3/models",
            "https://api.eu.edenai.run/v3/embeddings/models",
        ]

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_strips_trailing_slash(self, mock_get):
        """Test that trailing slash is stripped from base_url."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        get_edenai_models(
            api_key="test-key",
            base_url="https://api.edenai.run/v3/",
            model_type="language",
        )

        assert mock_get.call_args.args[0] == "https://api.edenai.run/v3/models"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_edenai_models_missing_context_length(self, mock_get):
        """A model without context_length yields context_window None."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "ionos/openai/gpt-oss-120b", "owned_by": "ionos"}]
        }
        mock_get.return_value = mock_response

        models = get_edenai_models(api_key="test-key", model_type="language")

        assert len(models) == 1
        assert models[0].context_window is None
        assert models[0].owned_by == "ionos"

    @patch("esperanto.model_discovery.httpx.get")
    def test_factory_filters_edenai_by_model_type(self, mock_get):
        """AIFactory.get_provider_models forwards model_type to Eden AI."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "text-embedding-3-small", "owned_by": "openai"}]
        }
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models("edenai", model_type="embedding")

        assert mock_get.call_count == 1
        assert (
            mock_get.call_args.args[0]
            == "https://api.edenai.run/v3/embeddings/models"
        )
        assert [m.type for m in models] == ["embedding"]

    @patch("esperanto.model_discovery.httpx.get")
    def test_factory_filters_edenai_by_model_type_on_eu_endpoint(self, mock_get):
        """The same filtering holds when the EU base URL is supplied."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "mistral-embed", "owned_by": "mistral"}]
        }
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models(
            "edenai",
            model_type="embedding",
            base_url="https://api.eu.edenai.run/v3",
        )

        assert (
            mock_get.call_args.args[0]
            == "https://api.eu.edenai.run/v3/embeddings/models"
        )
        assert [m.id for m in models] == ["mistral-embed"]

    @patch("esperanto.model_discovery.httpx.get")
    def test_empty_model_type_does_not_poison_the_unfiltered_cache(self, mock_get):
        """An empty model_type matches no listing, and must not be cached as None.

        Both values are falsy, so coercing one into the other would make the
        empty call store its empty result under the key the unfiltered call
        reads, and every later unfiltered call would return nothing.
        """
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": [{"id": "gpt-5.5"}]}
        mock_get.return_value = mock_response

        assert get_edenai_models(api_key="test-key", model_type="") == []
        assert mock_get.call_count == 0

        models = get_edenai_models(api_key="test-key")

        assert [call.args[0] for call in mock_get.call_args_list] == [
            "https://api.edenai.run/v3/models",
            "https://api.edenai.run/v3/embeddings/models",
        ]
        assert [m.type for m in models] == ["language", "embedding"]


class TestSiliconFlowDiscovery:
    """Test SiliconFlow model discovery."""

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_siliconflow_models_success(self, mock_get):
        """Test successful SiliconFlow model discovery."""
        _model_cache.clear()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "deepseek-ai/DeepSeek-V3.1-Terminus", "owned_by": "siliconflow"},
                {"id": "Qwen/Qwen3-235B-A22B", "owned_by": "siliconflow"},
            ]
        }
        mock_get.return_value = mock_response

        models = get_siliconflow_models(api_key="test-key")

        assert len(models) == 2
        assert all(isinstance(m, Model) for m in models)
        assert models[0].id == "deepseek-ai/DeepSeek-V3.1-Terminus"
        assert mock_get.call_args.args[0] == "https://api.siliconflow.com/v1/models"

    def test_get_siliconflow_models_no_api_key(self):
        """Test that ValueError is raised when API key is missing."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="SiliconFlow API key not found"):
                get_siliconflow_models()

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_siliconflow_models_cn_base_url_param(self, mock_get):
        """Test that explicit base_url can target the China endpoint."""
        _model_cache.clear()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        get_siliconflow_models(
            api_key="test-key",
            base_url="https://api.siliconflow.cn/v1",
        )

        assert mock_get.call_args.args[0] == "https://api.siliconflow.cn/v1/models"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_siliconflow_models_strips_trailing_slash(self, mock_get):
        """Test that trailing slash is stripped from base_url."""
        _model_cache.clear()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        get_siliconflow_models(
            api_key="test-key",
            base_url="https://api.siliconflow.com/v1/",
        )

        assert mock_get.call_args.args[0] == "https://api.siliconflow.com/v1/models"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_siliconflow_models_empty_owned_by_falls_back(self, mock_get):
        """Test empty owned_by values fall back to the provider owner."""
        _model_cache.clear()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "Qwen/Qwen3-235B-A22B", "owned_by": ""}]
        }
        mock_get.return_value = mock_response

        models = get_siliconflow_models(api_key="test-key")

        assert models[0].owned_by == "siliconflow"

    @patch("esperanto.model_discovery.httpx.get")
    def test_get_siliconflow_models_base_url_from_env(self, mock_get):
        """Test that SILICONFLOW_BASE_URL is used when no explicit base_url is given."""
        _model_cache.clear()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}
        mock_get.return_value = mock_response

        with patch.dict(
            os.environ,
            {
                "SILICONFLOW_API_KEY": "env-key",
                "SILICONFLOW_BASE_URL": "https://api.siliconflow.cn/v1",
            },
        ):
            get_siliconflow_models()

        assert mock_get.call_args.args[0] == "https://api.siliconflow.cn/v1/models"


class TestMiniMaxDiscovery:
    """Test MiniMax language and TTS model discovery."""

    @patch("esperanto.model_discovery.get_openai_compatible_models")
    def test_get_minimax_models_enriches_context_and_adds_tts(self, mock_discovery):
        mock_discovery.return_value = [
            Model(id="MiniMax-M4", owned_by="minimax"),
            Model(id="MiniMax-M4-Highspeed", owned_by="minimax"),
            # IDs are matched case-insensitively.
            Model(id="minimax-m4-highspeed", owned_by="minimax"),
            Model(id="MiniMax-M3.1-Flash", owned_by="minimax"),
            Model(id="MiniMax-M3", owned_by="minimax"),
            Model(id="MiniMax-M2.7", owned_by="minimax"),
        ]

        models = get_minimax_models(api_key="test-key")

        by_id = {model.id: model for model in models}
        assert by_id["MiniMax-M4"].context_window == 1_000_000
        assert by_id["MiniMax-M4-Highspeed"].context_window == 1_000_000
        assert by_id["minimax-m4-highspeed"].context_window == 1_000_000
        assert by_id["MiniMax-M3.1-Flash"].context_window == 1_000_000
        assert by_id["MiniMax-M3"].context_window == 1_000_000
        assert by_id["MiniMax-M3"].type == "language"
        assert by_id["MiniMax-M2.7"].context_window == 204_800
        assert by_id["speech-2.8-hd"].type == "text_to_speech"
        mock_discovery.assert_called_once_with(
            base_url="https://api.minimax.io/v1",
            api_key="test-key",
        )

    @patch("esperanto.model_discovery.get_openai_compatible_models")
    def test_get_minimax_models_can_filter_tts_without_http(self, mock_discovery):
        with patch.dict(os.environ, {}, clear=True):
            models = get_minimax_models(model_type="text_to_speech")

        assert models
        assert all(model.type == "text_to_speech" for model in models)
        mock_discovery.assert_not_called()

    def test_get_minimax_models_requires_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="MiniMax API key not found"):
                get_minimax_models()

class TestProviderRegistry:
    """Test the provider registry."""

    def test_registry_contains_all_providers(self):
        """Test that registry has entries for all supported providers."""
        expected_providers = [
            "openai", "openai-compatible", "anthropic", "google", "vertex", "mistral",
            "groq", "deepseek", "siliconflow", "ollama", "openrouter", "xai",
            "perplexity", "jina", "voyage", "azure", "transformers", "minimax"
        ]

        for provider in expected_providers:
            assert provider in PROVIDER_MODELS_REGISTRY

    def test_registry_functions_are_callable(self):
        """Test that all registry entries are callable functions."""
        for provider, func in PROVIDER_MODELS_REGISTRY.items():
            assert callable(func), f"{provider} registry entry is not callable"


class TestAIFactoryIntegration:
    """Test AIFactory.get_provider_models() integration."""

    def test_get_provider_models_openai(self):
        """Test AIFactory.get_provider_models() for OpenAI."""
        # Patch the registry instead of the function
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[Model(id="gpt-4", owned_by="openai")])
            mock_registry["openai"] = mock_func

            models = AIFactory.get_provider_models("openai", api_key="test-key")

            assert len(models) == 1
            assert models[0].id == "gpt-4"
            mock_func.assert_called_once()

    def test_get_provider_models_anthropic(self):
        """Test AIFactory.get_provider_models() for Anthropic."""
        # Patch the registry
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[Model(id="claude-3-opus", owned_by="anthropic")])
            mock_registry["anthropic"] = mock_func

            models = AIFactory.get_provider_models("anthropic")

            assert len(models) == 1
            mock_func.assert_called_once()

    def test_get_provider_models_invalid_provider(self):
        """Test that invalid provider raises ValueError."""
        with pytest.raises(ValueError, match="Provider 'invalid' not supported"):
            AIFactory.get_provider_models("invalid")

    def test_get_provider_models_with_model_type(self):
        """Test that model_type is passed to OpenAI discovery."""
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[])
            mock_registry["openai"] = mock_func

            AIFactory.get_provider_models("openai", api_key="test", model_type="embedding")

            # Should pass model_type in config
            call_args = mock_func.call_args
            assert call_args.kwargs.get("model_type") == "embedding"

    def test_get_provider_models_passes_model_type_to_minimax(self):
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[])
            mock_registry["minimax"] = mock_func

            AIFactory.get_provider_models(
                "minimax", api_key="test", model_type="text_to_speech"
            )

            mock_func.assert_called_once_with(
                api_key="test", model_type="text_to_speech"
            )

    def test_get_provider_models_flattens_config_dict(self):
        """Test provider model discovery accepts the same config dict shape as factory creation."""
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[])
            mock_registry["openai"] = mock_func

            AIFactory.get_provider_models(
                "openai",
                config={
                    "api_key": "config-key",
                    "base_url": "https://custom.openai-compatible.test/v1",
                },
            )

            mock_func.assert_called_once_with(
                api_key="config-key",
                base_url="https://custom.openai-compatible.test/v1",
            )

    def test_get_provider_models_direct_config_overrides_nested_config(self):
        """Test direct discovery kwargs override nested config dict values."""
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[])
            mock_registry["openai"] = mock_func

            AIFactory.get_provider_models(
                "openai",
                config={
                    "api_key": "config-key",
                    "base_url": "https://config.example/v1",
                },
                base_url="https://direct.example/v1",
            )

            mock_func.assert_called_once_with(
                api_key="config-key",
                base_url="https://direct.example/v1",
            )

    @pytest.mark.parametrize("nested_config", [False, 0, "", []])
    def test_get_provider_models_rejects_falsey_non_dict_config(self, nested_config):
        """Test falsey non-dict nested config values are not silently ignored."""
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[])
            mock_registry["openai"] = mock_func

            with pytest.raises(TypeError, match="config must be a dictionary"):
                AIFactory.get_provider_models("openai", config=nested_config)

            mock_func.assert_not_called()

    def test_get_provider_models_ignores_none_nested_config(self):
        """Test explicit None keeps the optional nested config behavior."""
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[])
            mock_registry["openai"] = mock_func

            AIFactory.get_provider_models("openai", config=None, api_key="direct-key")

            mock_func.assert_called_once_with(api_key="direct-key")

    def test_get_provider_models_case_insensitive(self):
        """Test that provider names are case-insensitive."""
        with patch.dict("esperanto.model_discovery.PROVIDER_MODELS_REGISTRY") as mock_registry:
            mock_func = MagicMock(return_value=[])
            mock_registry["openai"] = mock_func

            AIFactory.get_provider_models("OpenAI", api_key="test")
            AIFactory.get_provider_models("OPENAI", api_key="test")

            assert mock_func.call_count == 2


@pytest.mark.parametrize("provider", ["openai", "openai-compatible"])
class TestModelCacheIntegration:
    """Exercise the public discovery API with an isolated cache and fake catalogs."""

    @pytest.fixture(autouse=True)
    def isolate_cache(self, monkeypatch):
        from esperanto.utils.model_cache import ModelCache

        monkeypatch.setattr("esperanto.model_discovery._model_cache", ModelCache())

    @pytest.fixture
    def credential(self):
        return secrets.token_hex(16)

    @pytest.fixture
    def discover(self, provider, credential):
        def lookup(key=credential, endpoint="https://example.invalid/v1", kind="language"):
            return AIFactory.get_provider_models(provider, api_key=key, base_url=endpoint, model_type=kind)

        return lookup

    @pytest.fixture
    def get(self):
        with patch("esperanto.model_discovery.httpx.get") as request:
            request.side_effect = [
                httpx.Response(200, json={"data": [{"id": f"gpt-{i}"}, {"id": "gpt-9"}, {"id": "text-embedding-test"}]})
                for i in range(4)
            ]
            yield request

    def test_cache_identity(self, discover, get, credential):
        from esperanto.model_discovery import _model_cache as cache

        key = secrets.token_hex(16)
        assert discover()[0].id == "gpt-0"
        assert discover(key)[0].id == "gpt-1"
        assert discover()[0].id == "gpt-0"
        assert get.call_count == 2
        assert discover(endpoint="https://other.invalid/v1")[0].id == "gpt-2"
        assert get.call_count == 3
        assert all(credential not in token and key not in token for token in cache._cache)

    def test_native_model_type_filter(self, provider, get):
        lookup = get_openai_models if provider == "openai" else get_openai_compatible_models
        config = {"api_key": secrets.token_hex(16), "base_url": "https://example.invalid/v1"}
        assert lookup(**config, model_type="language")[0].id == "gpt-0"
        assert lookup(**config, model_type="embedding")[0].id == "text-embedding-test"
        assert lookup(**config, model_type="language")[0].id == "gpt-0"
        assert get.call_count == 2

    def test_anonymous_catalog(self, provider, discover, get, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert discover()[0].id == "gpt-0"
        if provider == "openai":
            with pytest.raises(ValueError, match="API key"):
                discover(None)
            assert get.call_count == 1
        else:
            assert discover(None)[0].id == "gpt-1"
            assert "Authorization" not in get.call_args.kwargs["headers"]
            assert discover("")[0].id == "gpt-1"
            assert discover()[0].id == "gpt-0"
            assert get.call_count == 2

    def test_cache_isolates_cold_and_warm_results(self, discover, get):
        cold = discover()
        expected = cold.copy()
        cold.clear()
        warm = discover()
        assert warm == expected
        warm.append(expected[0])
        reordered = discover()
        assert reordered == expected
        reordered.sort(key=lambda model: model.id, reverse=True)
        assert reordered != expected
        assert discover() == expected
        assert get.call_count == 1

    def test_cache_expiration(self, discover, get):
        with patch("esperanto.utils.model_cache.time") as clock:
            clock.time.return_value = 100
            assert discover()[0].id == "gpt-0"
            clock.time.return_value = 3699
            assert discover()[0].id == "gpt-0"
            clock.time.return_value = 3701
            assert discover()[0].id == "gpt-1"
            assert get.call_count == 2


class TestErrorHandling:
    """Test error handling in discovery functions."""

    @patch("esperanto.model_discovery.httpx.get")
    def test_http_timeout_error(self, mock_get):
        """Test that HTTP timeout errors are handled."""
        mock_get.side_effect = httpx.TimeoutException("Request timed out")

        with pytest.raises(RuntimeError, match="Failed to fetch OpenAI models"):
            get_openai_models(api_key="test-key")

    @patch("esperanto.model_discovery.httpx.get")
    def test_network_error(self, mock_get):
        """Test that network errors are handled."""
        mock_get.side_effect = httpx.NetworkError("Connection failed")

        with pytest.raises(RuntimeError, match="Failed to fetch OpenAI models"):
            get_openai_models(api_key="test-key")

    @patch("esperanto.model_discovery.httpx.get")
    def test_malformed_response(self, mock_get):
        """Test handling of malformed API responses."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("Invalid JSON")
        mock_get.return_value = mock_response

        with pytest.raises(Exception):  # Should propagate the JSON error
            get_openai_models(api_key="test-key")


class TestProfileModelDiscovery:
    """Test model discovery for built-in and user-registered OpenAI-compatible profiles (#493)."""

    @pytest.fixture(autouse=True)
    def isolate_cache_and_profiles(self, monkeypatch):
        from esperanto.providers.llm.profiles import _USER_PROFILES
        from esperanto.utils.model_cache import ModelCache

        monkeypatch.setattr("esperanto.model_discovery._model_cache", ModelCache())
        _USER_PROFILES.clear()
        for var in (
            "DASHSCOPE_API_KEY",
            "DASHSCOPE_BASE_URL",
            "NOVITA_API_KEY",
            "NOVITA_BASE_URL",
            "ZAI_API_KEY",
            "ZAI_BASE_URL",
            "PPQ_API_KEY",
            "PPQ_BASE_URL",
            "OMLX_API_KEY",
            "OMLX_API_BASE",
            "CUSTOM_PROFILE_KEY",
            "CUSTOM_PROFILE_URL",
        ):
            monkeypatch.delenv(var, raising=False)
        yield
        _USER_PROFILES.clear()

    @pytest.mark.parametrize(
        "provider,expected_url,sample_id",
        [
            ("dashscope", "https://dashscope.aliyuncs.com/compatible-mode/v1/models", "qwen-plus"),
            ("novita", "https://api.novita.ai/openai/models", "moonshotai/kimi-k2.5"),
            ("zai", "https://api.z.ai/api/paas/v4/models", "glm-5.2"),
            ("omlx", "http://localhost:11435/v1/models", "qwen3-8b-4bit"),
        ],
    )
    @patch("esperanto.model_discovery.httpx.get")
    def test_builtin_profiles_discover_with_explicit_args(
        self, mock_get, provider, expected_url, sample_id
    ):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": sample_id, "owned_by": None, "context_length": 131072}]
        }
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models(provider, api_key="test-key")

        assert len(models) == 1
        assert models[0].id == sample_id
        assert models[0].context_window == 131072
        assert models[0].owned_by != "unknown"
        assert mock_get.call_args.args[0] == expected_url
        assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"

    @pytest.mark.parametrize(
        "provider,key_env,url_env,custom_url,sample_id",
        [
            ("dashscope", "DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            ("novita", "NOVITA_API_KEY", "NOVITA_BASE_URL", "https://custom.novita.test/openai/", "moonshotai/kimi-k2.5"),
            ("zai", "ZAI_API_KEY", "ZAI_BASE_URL", "https://custom.z.ai/v4", "glm-5.2"),
            ("omlx", "OMLX_API_KEY", "OMLX_API_BASE", "http://localhost:9999/v1", "mlx-llama"),
        ],
    )
    @patch("esperanto.model_discovery.httpx.get")
    def test_profiles_read_key_and_url_from_env(
        self, mock_get, monkeypatch, provider, key_env, url_env, custom_url, sample_id
    ):
        monkeypatch.setenv(key_env, "env-secret")
        monkeypatch.setenv(url_env, custom_url)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": [{"id": sample_id, "owned_by": "upstream"}]}
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models(provider)

        assert [m.id for m in models] == [sample_id]
        assert models[0].owned_by == BUILTIN_PROFILES[provider].owned_by
        assert mock_get.call_args.args[0] == f"{custom_url.rstrip('/')}/models"
        assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer env-secret"

    @patch("esperanto.model_discovery.httpx.get")
    def test_explicit_args_and_config_dict_override_env(self, mock_get, monkeypatch):
        monkeypatch.setenv("DASHSCOPE_API_KEY", "env-key")
        monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://env.example/v1")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": [{"id": "qwen-plus"}]}
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models(
            "dashscope",
            config={"api_key": "cfg-key", "base_url": "https://cfg.example/v1"},
            base_url="https://direct.example/v1/",
        )

        assert [m.id for m in models] == ["qwen-plus"]
        assert mock_get.call_args.args[0] == "https://direct.example/v1/models"
        assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer cfg-key"

    @pytest.mark.parametrize("provider", ["dashscope", "novita", "zai", "ppq"])
    def test_hosted_profiles_require_api_key(self, provider):
        with pytest.raises(ValueError, match="API key not found"):
            AIFactory.get_provider_models(provider)

    @patch("esperanto.model_discovery.httpx.get")
    def test_omlx_works_without_api_key(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "qwen3-8b-4bit"}, {"id": "bge-m3"}]
        }
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models("omlx")

        assert [m.id for m in models] == ["qwen3-8b-4bit", "bge-m3"]
        assert all(m.owned_by == "oMLX" for m in models)
        assert mock_get.call_args.args[0] == "http://localhost:11435/v1/models"
        assert "Authorization" not in mock_get.call_args.kwargs["headers"]

    @patch("esperanto.model_discovery.httpx.get")
    def test_zai_applies_model_prefix_filter(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "glm-5.2", "owned_by": "zai"},
                {"id": "glm-4.5-flash", "owned_by": "zai"},
                {"id": "cogview-4", "owned_by": "zai"},
            ]
        }
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models("zai", api_key="test-key")

        assert [m.id for m in models] == ["glm-5.2", "glm-4.5-flash"]

    @patch("esperanto.model_discovery.httpx.get")
    def test_user_registered_profile_discovery_and_cache_isolation(self, mock_get):
        from esperanto.providers.llm.profiles import OpenAICompatibleProfile

        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="my-unfiltered",
                base_url="https://shared.example/v1",
                api_key_env="CUSTOM_PROFILE_KEY",
                requires_api_key=False,
                owned_by="SharedHost",
            )
        )
        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="my-filtered",
                base_url="https://shared.example/v1",
                api_key_env="CUSTOM_PROFILE_KEY",
                requires_api_key=False,
                model_prefix_filter="alpha-",
                owned_by="SharedHost",
            )
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "alpha-1"}, {"id": "beta-1"}]
        }
        mock_get.return_value = mock_response

        filtered = AIFactory.get_provider_models("my-filtered")
        unfiltered = AIFactory.get_provider_models("my-unfiltered")

        assert [m.id for m in filtered] == ["alpha-1"]
        assert [m.id for m in unfiltered] == ["alpha-1", "beta-1"]
        assert mock_get.call_count == 1

    @patch("esperanto.model_discovery.httpx.get")
    def test_user_profile_overrides_static_registry_in_discovery(self, mock_get):
        """User-registered profile takes precedence over PROVIDER_MODELS_REGISTRY."""
        from esperanto.providers.llm.profiles import OpenAICompatibleProfile

        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="deepseek",
                base_url="https://custom.deepseek.example/v1",
                api_key_env="CUSTOM_PROFILE_KEY",
                model_prefix_filter="custom-",
                owned_by="CustomDeepSeek",
            )
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "custom-chat"}, {"id": "other-model"}]
        }
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models("deepseek", api_key="custom-key")

        assert [m.id for m in models] == ["custom-chat"]
        assert models[0].owned_by == "CustomDeepSeek"
        assert mock_get.call_args.args[0] == "https://custom.deepseek.example/v1/models"
        assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer custom-key"

    @pytest.mark.parametrize(
        "provider,unsupported_type",
        [
            ("dashscope", "embedding"),
            ("dashscope", "speech_to_text"),
            ("novita", "text_to_speech"),
            ("zai", "embedding"),
            ("omlx", "speech_to_text"),
            ("omlx", "text_to_speech"),
            ("ppq", "reranker"),
        ],
    )
    @patch("esperanto.model_discovery.httpx.get")
    def test_profile_discovery_rejects_unsupported_model_type(
        self, mock_get, provider, unsupported_type
    ):
        """Unsupported modalities fail fast with ProviderCapabilityError before querying."""
        from esperanto.common_types import ProviderCapabilityError

        with pytest.raises(ProviderCapabilityError):
            AIFactory.get_provider_models(provider, api_key="k", model_type=unsupported_type)

        with pytest.raises(ProviderCapabilityError):
            AIFactory.get_provider_models(
                provider, config={"api_key": "k", "model_type": unsupported_type}
            )

        mock_get.assert_not_called()

    @patch("esperanto.model_discovery.httpx.get")
    def test_whitespace_and_empty_env_fallbacks(self, mock_get, monkeypatch):
        from esperanto.providers.llm.profiles import OpenAICompatibleProfile

        monkeypatch.setenv("DASHSCOPE_API_KEY", "   ")
        monkeypatch.setenv("DASHSCOPE_BASE_URL", "")
        with pytest.raises(ValueError, match="API key not found"):
            AIFactory.get_provider_models("dashscope")

        with pytest.raises(ValueError, match="API key not found"):
            AIFactory.get_provider_models("dashscope", api_key="   ")

        with pytest.raises(ValueError, match="base_url is required"):
            get_openai_compatible_models(base_url="   ")

        # Empty OMLX_API_KEY and empty DASHSCOPE_BASE_URL fall back cleanly.
        monkeypatch.setenv("OMLX_API_KEY", "")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": [{"id": "qwen3-8b"}]}
        mock_get.return_value = mock_response

        models = AIFactory.get_provider_models("omlx", api_key="  ")
        assert [m.id for m in models] == ["qwen3-8b"]
        assert "Authorization" not in mock_get.call_args.kwargs["headers"]

        models = AIFactory.get_provider_models("dashscope", api_key="valid-key", base_url="  ")
        assert [m.id for m in models] == ["qwen3-8b"]
        assert (
            mock_get.call_args.args[0]
            == "https://dashscope.aliyuncs.com/compatible-mode/v1/models"
        )

        # Profile with empty or None base_url raises ValueError (never AttributeError).
        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="no-url-profile",
                base_url="",
                api_key_env="CUSTOM_PROFILE_KEY",
                requires_api_key=False,
            )
        )
        with pytest.raises(ValueError, match="base URL not found"):
            AIFactory.get_provider_models("no-url-profile")

        bad_profile = OpenAICompatibleProfile(
            name="none-url-profile",
            base_url=None,  # type: ignore[arg-type]
            api_key_env="CUSTOM_PROFILE_KEY",
            requires_api_key=False,
        )
        AIFactory.register_openai_compatible_profile(bad_profile)
        with pytest.raises(ValueError, match="base URL not found"):
            AIFactory.get_provider_models("none-url-profile")

    @patch("esperanto.model_discovery.httpx.get")
    def test_malformed_upstream_payloads_handled(self, mock_get):
        bad_root = MagicMock()
        bad_root.status_code = 200
        bad_root.json.return_value = ["not-a-dict"]
        mock_get.return_value = bad_root

        with pytest.raises(RuntimeError, match="expected JSON object"):
            AIFactory.get_provider_models("omlx")

        mixed = MagicMock()
        mixed.status_code = 200
        mixed.json.return_value = {
            "data": [
                "bad-entry",
                {"id": ""},
                {"owned_by": "missing-id"},
                {"id": "valid-model", "owned_by": None},
            ]
        }
        mock_get.return_value = mixed

        models = AIFactory.get_provider_models("omlx")
        assert [m.id for m in models] == ["valid-model"]
        assert models[0].owned_by == "oMLX"

    @patch("esperanto.model_discovery.httpx.get")
    def test_model_type_never_hides_unfamiliar_names(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "glm-5.2", "owned_by": "zai"},
                {"id": "qwen-plus", "owned_by": "dashscope"},
                {"id": "claude-sonnet-5", "owned_by": "anthropic"},
                {"id": "moonshotai/kimi-k2.5", "owned_by": "novita"},
                {"id": "auto", "owned_by": "ppq"},
                {"id": "my-butts-model", "owned_by": "custom"},
                {"id": "nova-3", "owned_by": "deepgram"},
                {"id": "deepgram_aura_2", "owned_by": "deepgram"},
                {"id": "bge-m3", "owned_by": "omlx"},
                {"id": "gpt-4o", "owned_by": "openai"},
                {"id": "text-embedding-3-small", "owned_by": "openai"},
                {"id": "whisper-1", "owned_by": "openai"},
                {"id": "gpt-4o-transcribe", "owned_by": "openai"},
                {"id": "tts-1", "owned_by": "openai"},
                {"id": "gpt-4o-mini-tts", "owned_by": "openai"},
                {"id": "gpt-realtime-2.1-mini", "owned_by": "openai"},
                {"id": "gpt-4o-audio-preview", "owned_by": "openai"},
                {"id": "openai/gpt-oss-120b", "owned_by": "openai"},
                {"id": "chatgpt-4o-latest", "owned_by": "openai"},
                {"id": "intfloat/multilingual-e5-large-instruct", "owned_by": "custom"},
                {"id": "e5-mistral-7b-instruct", "owned_by": "custom"},
                {"id": "hkunlp/instructor-large", "owned_by": "custom"},
                {"id": "GPT-SoVITS-v2", "owned_by": "custom"},
                {"id": "ChatTTS", "owned_by": "custom"},
            ]
        }
        mock_get.return_value = mock_response

        # Direct get_openai_compatible_models: unfamiliar names pass through on EVERY model_type,
        # while unmistakable opposite-modality IDs are filtered out.
        compat_lang = {
            m.id
            for m in get_openai_compatible_models(
                base_url="https://compat.example/v1", model_type="language"
            )
        }
        assert {
            "glm-5.2",
            "qwen-plus",
            "claude-sonnet-5",
            "moonshotai/kimi-k2.5",
            "auto",
            "my-butts-model",
            "gpt-4o",
            "gpt-realtime-2.1-mini",
            "gpt-4o-audio-preview",
        } <= compat_lang
        assert {
            "text-embedding-3-small",
            "whisper-1",
            "gpt-4o-transcribe",
            "tts-1",
            "gpt-4o-mini-tts",
        }.isdisjoint(compat_lang)

        compat_emb = {
            m.id
            for m in get_openai_compatible_models(
                base_url="https://compat.example/v1", model_type="embedding"
            )
        }
        assert {"bge-m3", "text-embedding-3-small"} <= compat_emb
        assert {
            "gpt-4o",
            "whisper-1",
            "gpt-4o-transcribe",
            "tts-1",
            "gpt-4o-mini-tts",
        }.isdisjoint(compat_emb)

        compat_stt = {
            m.id
            for m in get_openai_compatible_models(
                base_url="https://compat.example/v1", model_type="speech_to_text"
            )
        }
        assert {
            "nova-3",
            "whisper-1",
            "gpt-4o-transcribe",
            "gpt-realtime-2.1-mini",
            "gpt-4o-audio-preview",
        } <= compat_stt
        assert {"gpt-4o", "text-embedding-3-small", "tts-1", "gpt-4o-mini-tts"}.isdisjoint(
            compat_stt
        )

        compat_tts = {
            m.id
            for m in get_openai_compatible_models(
                base_url="https://compat.example/v1", model_type="text_to_speech"
            )
        }
        assert {
            "deepgram_aura_2",
            "tts-1",
            "gpt-4o-mini-tts",
            "gpt-realtime-2.1-mini",
            "gpt-4o-audio-preview",
        } <= compat_tts
        assert {"gpt-4o", "text-embedding-3-small", "whisper-1", "gpt-4o-transcribe"}.isdisjoint(
            compat_tts
        )

        # "gpt", "chat" and "instruct" in a name do not make it a language model.
        ambiguous = {
            "intfloat/multilingual-e5-large-instruct",
            "e5-mistral-7b-instruct",
            "hkunlp/instructor-large",
            "GPT-SoVITS-v2",
            "ChatTTS",
        }
        gpt_chat = {"gpt-4o", "openai/gpt-oss-120b", "chatgpt-4o-latest"}
        assert ambiguous | gpt_chat <= compat_lang
        for listed in (compat_emb, compat_stt, compat_tts):
            assert ambiguous <= listed
            assert gpt_chat.isdisjoint(listed)

        # Empty or unknown model_type must not drop all models.
        for passthrough_type in ("", "image"):
            all_ids = {
                m.id
                for m in get_openai_compatible_models(
                    base_url="https://compat.example/v1", model_type=passthrough_type
                )
            }
            assert len(all_ids) == 24

        # Factory discovery on profiles forwards model_type with direct kwarg beating nested config.
        ds = {m.id for m in AIFactory.get_provider_models("dashscope", api_key="k", model_type="language")}
        assert "qwen-plus" in ds and "text-embedding-3-small" not in ds

        zai = [m.id for m in AIFactory.get_provider_models("zai", api_key="k", model_type="language")]
        assert zai == ["glm-5.2"]

        omlx_emb = {
            m.id
            for m in AIFactory.get_provider_models(
                "omlx",
                config={"model_type": "language"},
                model_type="embedding",
            )
        }
        assert {"bge-m3", "text-embedding-3-small"} <= omlx_emb and "gpt-4o" not in omlx_emb

    PPQ_MODELS = {
        "language": ["auto", "gpt-4o"],
        "embedding": ["openai/text-embedding-3-small", "bge-m3"],
        "speech_to_text": ["nova-3", "nova-2"],
        "text_to_speech": ["deepgram_aura_2", "eleven_v3"],
    }

    @pytest.fixture
    def ppq_requests(self, monkeypatch):
        """Serve PPQ's listings and record what was requested."""
        rows = {k: [{"id": i} for i in ids] for k, ids in self.PPQ_MODELS.items()}
        rows["embedding"][0]["context_length"] = 8192
        listings = {
            "/v1/models": rows["language"],
            "/v1/models?type=embedding": rows["embedding"],
            "/v1/audio/models": {"tts": rows["text_to_speech"], "stt": rows["speech_to_text"]},
        }
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"data": listings[request.url.raw_path.decode()]})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        monkeypatch.setattr("esperanto.model_discovery.httpx.get", client.get)
        return requests

    @pytest.mark.parametrize(
        "model_type, urls",
        [
            ("language", ["/models"]),
            ("embedding", ["/models?type=embedding"]),
            ("speech_to_text", ["/audio/models"]),
            ("text_to_speech", ["/audio/models"]),
            (None, ["/models", "/models?type=embedding", "/audio/models"]),
        ],
    )
    def test_ppq_lists_each_type_from_its_own_endpoint(self, ppq_requests, model_type, urls):
        # Another type first: the listings must not share a cache entry.
        for other in self.PPQ_MODELS:
            if other != model_type:
                AIFactory.get_provider_models("ppq", api_key="k", model_type=other)
        ppq_requests.clear()

        models = AIFactory.get_provider_models("ppq", api_key="k", model_type=model_type)
        cached = AIFactory.get_provider_models("ppq", api_key="k", model_type=model_type)

        assert [str(r.url) for r in ppq_requests] == [f"https://api.ppq.ai/v1{u}" for u in urls]
        assert {r.headers["Authorization"] for r in ppq_requests} == {"Bearer k"}
        types = [model_type] if model_type else list(self.PPQ_MODELS)
        assert [(m.type, m.id) for m in models] == [(t, i) for t in types for i in self.PPQ_MODELS[t]]
        assert cached == models
        assert {m.owned_by for m in models} == {"PayPerQ"}
        windows = {m.id: m.context_window for m in models if m.context_window is not None}
        assert windows == (
            {"openai/text-embedding-3-small": 8192} if model_type in (None, "embedding") else {}
        )

    def test_ppq_reads_key_and_url_from_env(self, ppq_requests, monkeypatch):
        monkeypatch.setenv("PPQ_API_KEY", "env-secret")
        monkeypatch.setenv("PPQ_BASE_URL", "https://custom.ppq.test/v1/")

        AIFactory.get_provider_models("ppq", model_type="speech_to_text")

        [request] = ppq_requests
        assert str(request.url) == "https://custom.ppq.test/v1/audio/models"
        assert request.headers["Authorization"] == "Bearer env-secret"

    @pytest.mark.parametrize("data", [None, [], [{"id": "nova-3"}], "oops", {"stt": "oops"}])
    @patch("esperanto.model_discovery.httpx.get")
    def test_ppq_rejects_malformed_audio_listing(self, mock_get, data):
        mock_get.return_value = httpx.Response(200, json={"data": data})

        for _ in range(2):  # a failure is not cached
            with pytest.raises(RuntimeError, match="expected"):
                AIFactory.get_provider_models("ppq", api_key="k", model_type="speech_to_text")

    @patch("esperanto.model_discovery.httpx.get")
    def test_ppq_audio_without_models(self, mock_get):
        mock_get.return_value = httpx.Response(200, json={"data": {"stt": None, "tts": []}})

        for speech_type in ("speech_to_text", "text_to_speech"):
            assert AIFactory.get_provider_models("ppq", api_key="k", model_type=speech_type) == []

    @pytest.mark.parametrize("data", ["oops", {"a": 1}, 0, False])
    @patch("esperanto.model_discovery.httpx.get")
    def test_listing_that_is_not_a_list_raises(self, mock_get, data):
        mock_get.return_value = httpx.Response(200, json={"data": data})

        for _ in range(2):  # a failure is not cached
            with pytest.raises(RuntimeError, match="expected a list of models"):
                get_openai_compatible_models(base_url="https://compat.example/v1")

    @pytest.mark.parametrize("body", ["", "<html>Sign in</html>"])
    @patch("esperanto.model_discovery.httpx.get")
    def test_listing_that_is_not_json_raises(self, mock_get, body):
        mock_get.return_value = httpx.Response(200, text=body)

        with pytest.raises(RuntimeError, match="not JSON"):
            get_openai_compatible_models(base_url="https://compat.example/v1")

    @pytest.mark.parametrize("data", [None, []])
    @patch("esperanto.model_discovery.httpx.get")
    def test_empty_listing(self, mock_get, data):
        mock_get.return_value = httpx.Response(200, json={"data": data})

        assert get_openai_compatible_models(base_url="https://compat.example/v1") == []

    @pytest.mark.parametrize(
        "model_type, expected",
        [
            (None, ["gpt-4o", "text-embedding-3-small", "whisper-1", "tts-1", "bge-m3"]),
            ("language", ["gpt-4o", "bge-m3"]),
            ("embedding", ["text-embedding-3-small", "bge-m3"]),
            ("speech_to_text", ["whisper-1", "bge-m3"]),
            ("text_to_speech", ["tts-1", "bge-m3"]),
        ],
    )
    @patch("esperanto.model_discovery.httpx.get")
    def test_factory_applies_model_type_to_openai_compatible(self, mock_get, model_type, expected):
        ids = ["gpt-4o", "text-embedding-3-small", "whisper-1", "tts-1", "bge-m3"]
        mock_get.return_value = httpx.Response(200, json={"data": [{"id": i} for i in ids]})

        models = AIFactory.get_provider_models(
            "openai-compatible", base_url="https://compat.example/v1", model_type=model_type
        )

        assert [m.id for m in models] == expected

    @pytest.mark.parametrize("as_config", [False, True], ids=["argument", "config"])
    @patch("esperanto.model_discovery.httpx.get")
    def test_user_profile_leaves_other_types_to_the_provider(self, mock_get, as_config):
        """A language-only profile named `mistral` must not hide Mistral's other models."""
        from esperanto.providers.llm.profiles import OpenAICompatibleProfile

        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="mistral",
                base_url="https://gateway.example/v1",
                api_key_env="CUSTOM_PROFILE_KEY",
            )
        )
        mock_get.return_value = httpx.Response(200, json={"data": [{"id": "mistral-embed"}]})

        def discover(model_type):
            if as_config:
                config = {"api_key": "k", "model_type": model_type}
                return AIFactory.get_provider_models("mistral", config=config)
            return AIFactory.get_provider_models("mistral", api_key="k", model_type=model_type)

        assert [m.id for m in discover("embedding")] == ["mistral-embed"]
        assert mock_get.call_args.args[0] == "https://api.mistral.ai/v1/models"

        discover("language")
        assert mock_get.call_args.args[0] == "https://gateway.example/v1/models"

    @pytest.mark.parametrize(
        "row, expected",
        [
            ({"context_window": 1, "context_length": 2, "context_size": 3}, 1),
            ({"context_length": 2, "context_size": 3}, 2),
            ({"context_size": 3}, 3),
            ({"context_window": None, "context_size": 3}, 3),
            ({}, None),
        ],
    )
    @patch("esperanto.model_discovery.httpx.get")
    def test_context_window_field_names(self, mock_get, row, expected):
        """Novita sends `context_size`, PPQ and OpenRouter `context_length`."""
        mock_get.return_value = httpx.Response(200, json={"data": [{"id": "m", **row}]})

        [model] = AIFactory.get_provider_models("novita", api_key="k")

        assert model.context_window == expected

    @pytest.mark.parametrize(
        "profile_owner, upstream, expected",
        [
            ("Gateway", "upstream", "Gateway"),
            (None, "upstream", "upstream"),
            (None, None, "my-gateway"),
        ],
    )
    @patch("esperanto.model_discovery.httpx.get")
    def test_profile_owned_by_overrides_the_listing(
        self, mock_get, profile_owner, upstream, expected
    ):
        from esperanto.providers.llm.profiles import OpenAICompatibleProfile

        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="my-gateway",
                base_url="https://gateway.example/v1",
                api_key_env="CUSTOM_PROFILE_KEY",
                owned_by=profile_owner,
            )
        )
        mock_get.return_value = httpx.Response(
            200, json={"data": [{"id": "m", "owned_by": upstream}]}
        )

        [model] = AIFactory.get_provider_models("my-gateway", api_key="k")

        assert model.owned_by == expected

    @patch("esperanto.model_discovery.httpx.get")
    def test_every_builtin_profile_has_model_discovery(self, mock_get, monkeypatch):
        """Guardrail: every profile in BUILTIN_PROFILES must work with AIFactory.get_provider_models()."""
        from esperanto.model_discovery import _model_cache

        for name, profile in BUILTIN_PROFILES.items():
            _model_cache.clear()
            monkeypatch.delenv(profile.api_key_env, raising=False)
            if profile.base_url_env:
                monkeypatch.delenv(profile.base_url_env, raising=False)

            # Eden AI requires a key for inference (profile.requires_api_key=True),
            # but its /v3/models and /v3/embeddings/models listings are public.
            if profile.requires_api_key and name != "edenai":
                with pytest.raises(ValueError, match="API key"):
                    AIFactory.get_provider_models(name)

            mock_get.reset_mock()
            sample_id = f"{profile.model_prefix_filter or 'sample'}-model"
            mock_response = MagicMock()
            mock_response.status_code = 200
            rows = [{"id": sample_id, "owned_by": profile.owned_by or name}]
            mock_response.json.return_value = {"data": rows}
            audio_response = MagicMock(status_code=200)
            audio_response.json.return_value = {"data": {"stt": rows, "tts": rows}}
            mock_get.side_effect = lambda url, _ok=mock_response, _audio=audio_response, **_: (
                _audio if url.endswith("/audio/models") else _ok
            )

            kwargs = {"api_key": "test-key"} if profile.requires_api_key else {}
            models = AIFactory.get_provider_models(name, **kwargs)
            assert mock_get.called, f"Built-in profile '{name}' never queried its models endpoint"
            assert any(
                call.args[0].startswith(profile.base_url.rstrip("/"))
                for call in mock_get.call_args_list
            ), f"Built-in profile '{name}' did not query {profile.base_url}"
            assert any(m.id == sample_id for m in models), (
                f"Built-in profile '{name}' did not discover sample model '{sample_id}'"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestInstanceModelListing:
    """Test that `_get_models` of a provider instance is not cut at the first page."""

    @pytest.mark.parametrize(
        ("create", "provider", "rows_key", "size_param", "default_size"),
        [
            (AIFactory.create_language, "google", "models", "pageSize", 50),
            (AIFactory.create_embedding, "google", "models", "pageSize", 50),
            (AIFactory.create_language, "cohere", "models", "page_size", 20),
            (AIFactory.create_embedding, "cohere", "models", "page_size", 20),
            (AIFactory.create_reranker, "cohere", "models", "page_size", 20),
            (AIFactory.create_language, "anthropic", "data", "limit", 20),
        ],
    )
    def test_lists_more_than_the_default_page(
        self, create, provider, rows_key, size_param, default_size
    ):
        rows = [
            {
                "id": f"m{i}",
                "name": f"m{i}",
                "supportedGenerationMethods": ["generateContent", "embedContent"],
            }
            for i in range(60)
        ]
        sizes = []

        def handler(request: httpx.Request) -> httpx.Response:
            size = int(request.url.params.get(size_param, default_size))
            sizes.append(size)
            return httpx.Response(200, json={rows_key: rows[:size]})

        model = create(provider, "some-model", config={"api_key": "test-key"})
        model.client = httpx.Client(transport=httpx.MockTransport(handler))

        assert [m.id for m in model._get_models()] == [row["id"] for row in rows]
        assert sizes == [1000]

    @pytest.mark.parametrize(
        "create, expected",
        [
            # The same rule as `get_google_models()`: no embedding or image models.
            (AIFactory.create_language, "gemini-2.5-flash"),
            (AIFactory.create_embedding, "gemini-embedding-001"),
        ],
        ids=["language", "embedding"],
    )
    def test_google_lists_only_models_of_its_type(self, create, expected):
        rows = [
            {
                "name": "models/gemini-2.5-flash",
                "supportedGenerationMethods": ["generateContent", "countTokens"],
            },
            {
                "name": "models/gemini-embedding-001",
                "supportedGenerationMethods": ["embedContent"],
            },
            {"name": "models/imagen-4.0-generate-001", "supportedGenerationMethods": ["predict"]},
        ]
        model = create("google", expected, config={"api_key": "test-key"})
        model.client = httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"models": rows}))
        )

        assert [m.id for m in model._get_models()] == [expected]
