"""Tests for Azure OpenAI v1 GA API mode in the embedding provider.

v1 mode is inferred when the endpoint ends in ``/openai/v1``. The URL is then
versionless, the deployment travels in the ``model`` field, and ``api_version``
is optional. Any other endpoint keeps the classic deployment URL and still
requires ``api_version``.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from esperanto.providers.embedding.azure import AzureEmbeddingModel

V1_ENDPOINTS = [
    "https://res.openai.azure.com/openai/v1",
    "https://res.openai.azure.com/openai/v1/",
    "https://res.services.ai.azure.com/openai/v1",
]
CLASSIC_ENDPOINT = "https://res.openai.azure.com/"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Isolate every test from Azure settings present in the host environment."""
    for name in (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY_EMBEDDING",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_ENDPOINT_EMBEDDING",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_API_VERSION_EMBEDDING",
        "OPENAI_API_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)


def make_model(endpoint=CLASSIC_ENDPOINT, **kwargs):
    model = AzureEmbeddingModel(
        model_name="my-deployment",
        api_key="test-key",
        base_url=endpoint,
        **kwargs,
    )
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {"data": [{"embedding": [0.1, 0.2], "index": 0}]}
    model.client = MagicMock()
    model.client.post.return_value = response
    model.async_client = MagicMock()
    model.async_client.post = AsyncMock(return_value=response)
    return model


@pytest.mark.parametrize("endpoint", V1_ENDPOINTS)
class TestV1Mode:
    def test_init_without_api_version_does_not_raise(self, endpoint):
        model = make_model(endpoint)
        assert model.api_version is None

    def test_embed_uses_versionless_url_and_model_field(self, endpoint):
        model = make_model(endpoint)
        assert model.embed(["hello"]) == [[0.1, 0.2]]

        args, kwargs = model.client.post.call_args
        assert args[0] == f"{endpoint.rstrip('/')}/embeddings"
        assert kwargs["json"]["model"] == "my-deployment"
        assert kwargs["json"]["input"] == ["hello"]

    @pytest.mark.asyncio
    async def test_aembed_uses_versionless_url_and_model_field(self, endpoint):
        model = make_model(endpoint)
        assert await model.aembed(["hello"]) == [[0.1, 0.2]]

        args, kwargs = model.async_client.post.call_args
        assert args[0] == f"{endpoint.rstrip('/')}/embeddings"
        assert kwargs["json"]["model"] == "my-deployment"

    def test_api_version_kwarg_is_appended(self, endpoint):
        model = make_model(endpoint, api_version="2025-04-01-preview")
        model.embed(["hello"])

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint.rstrip('/')}/embeddings?api-version=2025-04-01-preview"
        )

    def test_api_version_from_env_is_appended(self, endpoint, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
        model = make_model(endpoint)
        model.embed(["hello"])

        args, _ = model.client.post.call_args
        assert args[0].endswith("/embeddings?api-version=2025-04-01-preview")


def test_v1_endpoint_from_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/openai/v1"
    )
    model = AzureEmbeddingModel(model_name="my-deployment")
    assert model._build_url() == "https://res.openai.azure.com/openai/v1/embeddings"


def test_v1_endpoint_from_modality_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", CLASSIC_ENDPOINT)
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT_EMBEDDING",
        "https://res.services.ai.azure.com/openai/v1/",
    )
    model = AzureEmbeddingModel(model_name="my-deployment")
    assert model._build_url() == (
        "https://res.services.ai.azure.com/openai/v1/embeddings"
    )


def test_v1_endpoint_from_azure_endpoint_kwarg_is_detected():
    model = AzureEmbeddingModel(
        model_name="my-deployment",
        api_key="test-key",
        azure_endpoint="https://res.openai.azure.com/openai/v1",
    )
    assert model._build_url() == "https://res.openai.azure.com/openai/v1/embeddings"


class TestClassicModeUnchanged:
    def test_requires_api_version(self):
        with pytest.raises(ValueError, match="Azure OpenAI API version not found"):
            AzureEmbeddingModel(
                model_name="my-deployment",
                api_key="test-key",
                base_url=CLASSIC_ENDPOINT,
            )

    def test_missing_api_version_error_mentions_v1(self):
        with pytest.raises(ValueError, match="/openai/v1"):
            AzureEmbeddingModel(
                model_name="my-deployment",
                api_key="test-key",
                base_url=CLASSIC_ENDPOINT,
            )

    def test_embed_uses_deployment_url(self):
        model = make_model(api_version="2024-10-21")
        model.embed(["hello"])

        args, kwargs = model.client.post.call_args
        assert args[0] == (
            "https://res.openai.azure.com/openai/deployments/my-deployment/"
            "embeddings?api-version=2024-10-21"
        )
        assert kwargs["json"]["model"] == "my-deployment"

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://res.openai.azure.com/openai/v1/proxy",
            "https://res.openai.azure.com/openai/v10",
            "https://res.openai.azure.com/v1",
        ],
    )
    def test_lookalike_endpoints_stay_classic(self, endpoint):
        model = make_model(endpoint, api_version="2024-10-21")
        model.embed(["hello"])

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint}/openai/deployments/my-deployment/embeddings"
            "?api-version=2024-10-21"
        )
