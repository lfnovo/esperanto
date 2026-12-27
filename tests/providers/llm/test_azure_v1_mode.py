"""Tests for Azure OpenAI v1 GA API mode in the language model provider.

v1 mode is inferred when the endpoint ends in ``/openai/v1``. The URL is then
versionless, the deployment travels in the ``model`` field, and ``api_version``
is optional. Any other endpoint keeps the classic deployment URL and still
requires ``api_version``.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from esperanto.providers.llm.azure import AzureLanguageModel

V1_ENDPOINTS = [
    "https://res.openai.azure.com/openai/v1",
    "https://res.openai.azure.com/openai/v1/",
    "https://res.services.ai.azure.com/openai/v1",
]
CLASSIC_ENDPOINT = "https://res.openai.azure.com/"
MESSAGES = [{"role": "user", "content": "Hello"}]
CHAT_RESPONSE = {
    "id": "chatcmpl-1",
    "choices": [
        {
            "finish_reason": "stop",
            "index": 0,
            "message": {"content": "Hi", "role": "assistant"},
        }
    ],
    "created": 1677652288,
    "model": "gpt-4o",
    "usage": {"completion_tokens": 1, "prompt_tokens": 1, "total_tokens": 2},
}
SSE_CHUNK = (
    'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hi",'
    '"role":"assistant"},"finish_reason":null}],"created":1,"model":"gpt-4o"}\n\n'
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Isolate every test from Azure settings present in the host environment."""
    for name in (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY_LLM",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_ENDPOINT_LLM",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_API_VERSION_LLM",
        "OPENAI_API_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)


def make_model(endpoint=CLASSIC_ENDPOINT, **config):
    model = AzureLanguageModel(
        model_name="my-deployment",
        api_key="test-key",
        base_url=endpoint,
        config=config,
    )
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = CHAT_RESPONSE
    model.client = MagicMock()
    model.client.post.return_value = response
    model.async_client = MagicMock()
    model.async_client.post = AsyncMock(return_value=response)
    return model


def stream_context(model):
    response = MagicMock()
    response.status_code = 200
    response.iter_text.return_value = [SSE_CHUNK, "data: [DONE]\n\n"]
    context = MagicMock()
    context.__enter__.return_value = response
    context.__exit__.return_value = None
    model.client.stream.return_value = context


def async_stream_context(model):
    response = MagicMock()
    response.status_code = 200

    async def aiter_text():
        yield SSE_CHUNK
        yield "data: [DONE]\n\n"

    response.aiter_text.return_value = aiter_text()
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=None)
    model.async_client.stream.return_value = context


@pytest.mark.parametrize("endpoint", V1_ENDPOINTS)
class TestV1Mode:
    def test_init_without_api_version_does_not_raise(self, endpoint):
        model = make_model(endpoint)
        assert model.api_version is None

    def test_chat_complete_uses_versionless_url_and_model_field(self, endpoint):
        model = make_model(endpoint)
        model.chat_complete(MESSAGES, stream=False)

        args, kwargs = model.client.post.call_args
        base = endpoint.rstrip("/")
        assert args[0] == f"{base}/chat/completions"
        assert kwargs["json"]["model"] == "my-deployment"

    @pytest.mark.asyncio
    async def test_achat_complete_uses_versionless_url_and_model_field(self, endpoint):
        model = make_model(endpoint)
        await model.achat_complete(MESSAGES, stream=False)

        args, kwargs = model.async_client.post.call_args
        base = endpoint.rstrip("/")
        assert args[0] == f"{base}/chat/completions"
        assert kwargs["json"]["model"] == "my-deployment"

    def test_streaming_uses_versionless_url_and_model_field(self, endpoint):
        model = make_model(endpoint)
        stream_context(model)
        chunks = list(model.chat_complete(MESSAGES, stream=True))

        args, kwargs = model.client.stream.call_args
        assert args == ("POST", f"{endpoint.rstrip('/')}/chat/completions")
        assert kwargs["json"]["model"] == "my-deployment"
        assert len(chunks) == 1

    @pytest.mark.asyncio
    async def test_async_streaming_uses_versionless_url_and_model_field(
        self, endpoint
    ):
        model = make_model(endpoint)
        async_stream_context(model)
        stream = await model.achat_complete(MESSAGES, stream=True)
        chunks = [chunk async for chunk in stream]

        args, kwargs = model.async_client.stream.call_args
        assert args == ("POST", f"{endpoint.rstrip('/')}/chat/completions")
        assert kwargs["json"]["model"] == "my-deployment"
        assert len(chunks) == 1

    def test_api_version_from_config_is_appended(self, endpoint):
        model = make_model(endpoint, api_version="2025-04-01-preview")
        model.chat_complete(MESSAGES, stream=False)

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint.rstrip('/')}/chat/completions?api-version=2025-04-01-preview"
        )

    def test_api_version_from_env_is_appended(self, endpoint, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
        model = make_model(endpoint)
        model.chat_complete(MESSAGES, stream=False)

        args, _ = model.client.post.call_args
        assert args[0].endswith("/chat/completions?api-version=2025-04-01-preview")


def test_v1_endpoint_from_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/openai/v1"
    )
    model = AzureLanguageModel(model_name="my-deployment")
    assert model._build_url("chat/completions") == (
        "https://res.openai.azure.com/openai/v1/chat/completions"
    )


def test_v1_endpoint_from_modality_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", CLASSIC_ENDPOINT)
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT_LLM", "https://res.services.ai.azure.com/openai/v1/"
    )
    model = AzureLanguageModel(model_name="my-deployment")
    assert model._build_url("chat/completions") == (
        "https://res.services.ai.azure.com/openai/v1/chat/completions"
    )


def test_v1_endpoint_from_config_azure_endpoint_is_detected():
    model = AzureLanguageModel(
        model_name="my-deployment",
        api_key="test-key",
        config={"azure_endpoint": "https://res.openai.azure.com/openai/v1"},
    )
    assert model._build_url("chat/completions") == (
        "https://res.openai.azure.com/openai/v1/chat/completions"
    )


class TestClassicModeUnchanged:
    def test_requires_api_version(self):
        with pytest.raises(ValueError, match="Azure OpenAI API version not found"):
            AzureLanguageModel(
                model_name="my-deployment",
                api_key="test-key",
                base_url=CLASSIC_ENDPOINT,
            )

    def test_missing_api_version_error_mentions_v1(self):
        with pytest.raises(ValueError, match="/openai/v1"):
            AzureLanguageModel(
                model_name="my-deployment",
                api_key="test-key",
                base_url=CLASSIC_ENDPOINT,
            )

    def test_chat_complete_uses_deployment_url(self):
        model = make_model(api_version="2024-10-21")
        model.chat_complete(MESSAGES, stream=False)

        args, kwargs = model.client.post.call_args
        assert args[0] == (
            "https://res.openai.azure.com/openai/deployments/my-deployment/"
            "chat/completions?api-version=2024-10-21"
        )
        assert kwargs["json"]["model"] == "my-deployment"

    def test_streaming_uses_deployment_url(self):
        model = make_model(api_version="2024-10-21")
        stream_context(model)
        list(model.chat_complete(MESSAGES, stream=True))

        args, _ = model.client.stream.call_args
        assert args == (
            "POST",
            "https://res.openai.azure.com/openai/deployments/my-deployment/"
            "chat/completions?api-version=2024-10-21",
        )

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
        model.chat_complete(MESSAGES, stream=False)

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint}/openai/deployments/my-deployment/chat/completions"
            "?api-version=2024-10-21"
        )
