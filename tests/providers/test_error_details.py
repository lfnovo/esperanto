"""API errors must keep the reason the provider gave, whatever the JSON shape."""

import httpx
import pytest

from esperanto.model_discovery import _model_cache, get_mistral_models
from esperanto.providers.embedding.jina import JinaEmbeddingModel
from esperanto.providers.embedding.mistral import MistralEmbeddingModel
from esperanto.providers.embedding.voyage import VoyageEmbeddingModel
from esperanto.providers.llm.mistral import MistralLanguageModel
from esperanto.providers.reranker.jina import JinaRerankerModel
from esperanto.providers.reranker.voyage import VoyageRerankerModel
from esperanto.providers.stt.mistral import MistralSpeechToTextModel
from esperanto.providers.tts.mistral import MistralTextToSpeechModel

RERANKER_CONFIG = {"config": {"normalize_scores": False}}

PROVIDERS = [
    pytest.param(JinaEmbeddingModel, {}, id="jina-embedding"),
    pytest.param(JinaRerankerModel, RERANKER_CONFIG, id="jina-reranker"),
    pytest.param(VoyageEmbeddingModel, {}, id="voyage-embedding"),
    pytest.param(VoyageRerankerModel, RERANKER_CONFIG, id="voyage-reranker"),
    pytest.param(MistralLanguageModel, {}, id="mistral-llm"),
    pytest.param(MistralEmbeddingModel, {}, id="mistral-embedding"),
    pytest.param(MistralSpeechToTextModel, {}, id="mistral-stt"),
    pytest.param(MistralTextToSpeechModel, {}, id="mistral-tts"),
]


@pytest.mark.parametrize("model_class, kwargs", PROVIDERS)
@pytest.mark.parametrize(
    "body",
    [
        {"detail": "Invalid model: foo"},
        {"object": "error", "message": "Invalid model: foo", "code": "1500"},
        {"error": "Invalid model: foo"},
        {"error": {"message": "Invalid model: foo"}},
    ],
    ids=["detail", "message", "error-string", "error-object"],
)
def test_error_keeps_reason(model_class, kwargs, body):
    model = model_class(api_key="test-key", **kwargs)
    with pytest.raises(RuntimeError, match="API error.*Invalid model: foo"):
        model._handle_error(httpx.Response(400, json=body))


@pytest.mark.parametrize("model_class, kwargs", PROVIDERS)
@pytest.mark.parametrize("empty", [None, ""], ids=["null", "empty"])
def test_empty_message_shows_the_body(model_class, kwargs, empty):
    model = model_class(api_key="test-key", **kwargs)
    body = {"error": {"message": empty, "code": "1500"}}
    with pytest.raises(RuntimeError, match='API error: .*400.*"code": ?"1500"'):
        model._handle_error(httpx.Response(400, json=body))


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"message": "Invalid API Key"}, "^Mistral API error: Invalid API Key$"),
        ({"detail": "Invalid API Key"}, "^Mistral API error: HTTP 401: .*Invalid API Key"),
        ({"message": None, "code": "1500"}, "^Mistral API error: HTTP 401: .*1500"),
        ({"message": "", "code": "1500"}, "^Mistral API error: HTTP 401: .*1500"),
    ],
    ids=["message", "detail", "null", "empty"],
)
def test_mistral_model_listing_keeps_reason(monkeypatch, body, expected):
    monkeypatch.setattr(
        "esperanto.model_discovery.httpx.get",
        lambda *args, **kwargs: httpx.Response(401, json=body),
    )
    _model_cache.clear()
    with pytest.raises(RuntimeError, match=expected):
        get_mistral_models(api_key="test-key")
