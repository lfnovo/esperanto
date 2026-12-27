"""Regression coverage for config assignment and embedding request boundaries."""

import json
import sys
import warnings
from unittest.mock import patch

import httpx
import pytest

from esperanto import AIFactory
from esperanto.providers.embedding.openai import OpenAIEmbeddingModel
from esperanto.providers.embedding.openai_compatible import (
    OpenAICompatibleEmbeddingModel,
)
from esperanto.providers.llm.openai import OpenAILanguageModel
from esperanto.providers.reranker.jina import JinaRerankerModel
from esperanto.providers.stt.openai import OpenAISpeechToTextModel
from esperanto.providers.tts.openai_compatible import OpenAICompatibleTextToSpeechModel
from esperanto.providers.vertex_auth import VertexAuthMixin
from esperanto.utils.connect import HttpConnectionMixin


@pytest.mark.parametrize(
    "cls,method,provider",
    [
        (OpenAILanguageModel, "chat_complete", "openai"),
        (OpenAIEmbeddingModel, "embed", "openai"),
        (JinaRerankerModel, "rerank", "jina"),
        (OpenAISpeechToTextModel, "transcribe", "openai"),
        (OpenAICompatibleTextToSpeechModel, "generate_speech", "openai-compatible"),
    ],
)
def test_config_does_not_invoke_or_shadow_members(cls, method, provider):
    config = {
        "api_key": "test",
        "base_url": "https://example.invalid",
        "provider": "other",
        "models": [],
        method: None,
        "_config": {"timeout": 1},
        "timeout": 23,
    }
    if cls is JinaRerankerModel:
        config["normalize_scores"] = True
    with (
        warnings.catch_warnings(),
        patch.object(cls, "_get_models", side_effect=AssertionError("getter invoked")),
        patch.object(HttpConnectionMixin, "_create_http_clients"),
    ):
        warnings.simplefilter("error", DeprecationWarning)
        model = cls(model_name="test", config=config)
    assert callable(getattr(model, method))
    assert model.provider == provider
    assert model._config["timeout"] == 23
    assert model._config["_config"] == {"timeout": 1}
    assert model._config["provider"] == "other"
    if method in {"transcribe", "generate_speech"}:
        assert model.timeout == 23


@pytest.mark.parametrize(
    "cls",
    [
        OpenAILanguageModel,
        OpenAIEmbeddingModel,
        OpenAICompatibleEmbeddingModel,
        JinaRerankerModel,
    ],
)
@pytest.mark.parametrize("legacy", [{}, {"timeout": 5}])
def test_private_config_warns_and_remains_ignored(cls, legacy):
    config = {"timeout": 30}
    if cls is JinaRerankerModel:
        config["normalize_scores"] = True
    with (
        patch.object(HttpConnectionMixin, "_create_http_clients"),
        pytest.warns(DeprecationWarning, match="_config=.*3.0.*Use config=") as caught,
    ):
        caller_line = sys._getframe().f_lineno + 1
        model = cls(
            model_name="test",
            api_key="test",
            base_url="https://example.invalid",
            _config=legacy,
            config=config,
        )
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert caught[0].lineno == caller_line
    assert "_config" not in model._config
    if cls is OpenAICompatibleEmbeddingModel:
        assert model.timeout == 30
    else:
        assert model._config["timeout"] == 30


def test_config_skips_shadowed_descriptors_and_class_constants():
    class Provider(HttpConnectionMixin):
        LIMIT = 10

        def _get_provider_type(self):
            return "embedding"

        @property
        def status(self):
            raise AssertionError("getter invoked")

    provider = Provider()
    vars(provider)["status"] = "initial"
    provider._apply_config_attributes({"status": "changed", "LIMIT": 1})
    assert vars(provider)["status"] == "initial"
    assert provider.LIMIT == 10


def test_config_applies_public_data_fields():
    with patch.object(HttpConnectionMixin, "_create_http_clients"):
        model = AIFactory.create_language(
            "perplexity",
            "sonar",
            config={
                "api_key": "test",
                "max_tokens": 70,
                "temperature": 0.25,
                "search_domain_filter": ["example.org"],
            },
        )
    assert model.max_tokens == 70
    assert model.temperature == 0.25
    assert model.search_domain_filter == ["example.org"]


HTTP_PROVIDERS = sorted(
    set(AIFactory._provider_modules["embedding"]) - {"transformers"}
)


@pytest.mark.parametrize("provider", HTTP_PROVIDERS)
@pytest.mark.parametrize("method", ["embed", "aembed"])
async def test_embedding_wire_config(provider, method, monkeypatch):
    monkeypatch.setenv("VERTEX_PROJECT", "test-project")
    monkeypatch.setattr(VertexAuthMixin, "_get_access_token", lambda self: "test-token")
    client_keys = {
        "api_key": "test-key",
        "base_url": "https://example.invalid",
        "organization": "test-org",
        "timeout": 23,
        "verify_ssl": True,
        "ssl_ca_bundle": "/local/test-ca.pem",
        "embed_batch_size": 2,
        "_profile_name": None if provider == "openai-compatible" else "local-profile",
        "_config": {"timeout": 1},
    }
    if provider == "azure":
        client_keys.update(
            azure_endpoint="https://example.invalid", api_version="2024-02-01"
        )
    options = {
        "openai": {"dimensions": 1, "encoding_format": "float", "user": "test"},
        "openai-compatible": {"dimensions": 1},
        "ollama": {"truncate": False, "keep_alive": "2m", "options": {"seed": 1}},
        "vertex": {"location": "europe-west1"},
        "jina": {"output_dimensions": 1},
        "cohere": {"input_type": "search_query"},
        "google": {"task_type": "retrieval.query"},
    }.get(provider, {"user": "test"})
    requests = []

    def respond(request):
        requests.append(request)
        vector = [0.25]
        body = {
            "google": {"embeddings": [{"values": vector}]},
            "vertex": {"predictions": [{"embeddings": {"values": vector}}]},
            "ollama": {"embeddings": [vector]},
            "cohere": {"embeddings": {"float": [vector]}},
        }.get(provider, {"data": [{"index": 0, "embedding": vector}]})
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(respond)
    with patch.object(HttpConnectionMixin, "_create_http_clients"):
        model = AIFactory.create_embedding(
            provider, "test", config={**client_keys, **options}
        )
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            model.client, model.async_client = sync_client, async_client
            result = (
                model.embed(["hello"])
                if method == "embed"
                else await model.aembed(["hello"])
            )
    assert result == [[0.25]]
    (request,) = requests
    payload = json.loads(request.content)
    assert not client_keys.keys() & payload.keys()
    assert "model_name" not in payload
    if provider == "vertex":
        # A custom base_url replaces the regional host; location stays in the path.
        assert request.url.host == "example.invalid"
        assert "/locations/europe-west1/" in request.url.path
    elif provider == "google":
        assert payload["requests"][0]["task_type"] == "RETRIEVAL_QUERY"
    elif provider == "jina":
        assert payload["dimensions"] == 1
    else:
        for key, value in options.items():
            assert payload[key] == value
