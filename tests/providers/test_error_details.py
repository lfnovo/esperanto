"""API errors must keep the reason the provider gave, whatever the JSON shape."""

import httpx
import pytest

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
