"""Offline tests for Azure ``to_langchain()`` in classic and v1 GA API modes.

Each test sends the LangChain request through an ``httpx.MockTransport`` so the
URL, headers and body the client would put on the wire are checked without
network access.
"""

import asyncio
import json
import ssl
from typing import Any, Dict, List

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from pydantic import BaseModel

from esperanto.providers.llm.azure import AzureLanguageModel

V1_ENDPOINTS = [
    "https://res.openai.azure.com/openai/v1",
    "https://res.openai.azure.com/openai/v1/",
    "https://res.services.ai.azure.com/openai/v1",
]
CLASSIC_ENDPOINT = "https://res.openai.azure.com/"
CHAT_RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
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


class Answer(BaseModel):
    text: str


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


@pytest.fixture
def captured(monkeypatch) -> List[httpx.Request]:
    """Route LangChain's HTTP clients through a transport that records requests."""
    requests: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=CHAT_RESPONSE)

    transport = httpx.MockTransport(handler)

    def fake_clients(self):
        return (
            httpx.Client(transport=transport),
            httpx.AsyncClient(transport=transport),
        )

    monkeypatch.setattr(
        AzureLanguageModel, "_create_langchain_http_clients", fake_clients
    )
    return requests


def make_model(endpoint: str, deployment: str = "my-deployment", **kwargs: Any):
    config: Dict[str, Any] = kwargs.pop("config", {})
    return AzureLanguageModel(
        model_name=deployment,
        api_key="test-key",
        base_url=endpoint,
        config=config,
        **kwargs,
    )


def invoke(chat) -> None:
    try:
        chat.invoke([HumanMessage(content="Hello")])
    finally:
        chat.http_client.close()
        asyncio.run(chat.http_async_client.aclose())


def body(request: httpx.Request) -> Dict[str, Any]:
    return json.loads(request.content)


@pytest.mark.parametrize("endpoint", V1_ENDPOINTS)
class TestV1Mode:
    def test_returns_chat_openai_without_api_version(self, endpoint, captured):
        chat = make_model(endpoint).to_langchain()

        assert isinstance(chat, ChatOpenAI)
        assert not isinstance(chat, AzureChatOpenAI)
        invoke(chat)

        (request,) = captured
        base = endpoint.rstrip("/")
        assert str(request.url) == f"{base}/chat/completions"
        assert body(request)["model"] == "my-deployment"
        assert request.headers["authorization"] == "Bearer test-key"

    def test_sends_configured_api_version(self, endpoint, captured):
        model = make_model(endpoint, config={"api_version": "preview"})
        invoke(model.to_langchain())

        (request,) = captured
        assert request.url.path.endswith("/openai/v1/chat/completions")
        assert request.url.params["api-version"] == "preview"
        assert "/deployments/" not in request.url.path

    def test_carries_sampling_settings(self, endpoint, captured):
        model = make_model(endpoint, temperature=0.3, top_p=0.7, max_tokens=256)
        invoke(model.to_langchain())

        payload = body(captured[0])
        assert payload["temperature"] == 0.3
        assert payload["top_p"] == 0.7
        # LangChain renames max_tokens on the wire, in classic mode as well.
        assert payload["max_completion_tokens"] == 256

    def test_carries_reasoning_handling(self, endpoint, captured):
        model = make_model(endpoint, deployment="o3-mini", max_tokens=512)
        invoke(model.to_langchain())

        payload = body(captured[0])
        assert payload["model"] == "o3-mini"
        assert payload["max_completion_tokens"] == 512
        assert "max_tokens" not in payload
        assert "top_p" not in payload

    def test_carries_gpt6_sampling_omission(self, endpoint, captured):
        model = make_model(
            endpoint, deployment="gpt-6-luna", temperature=0.4, top_p=0.8
        )
        invoke(model.to_langchain())

        payload = body(captured[0])
        for key in ("temperature", "top_p", "max_tokens"):
            assert key not in payload

    def test_carries_structured_output(self, endpoint, captured):
        model = make_model(
            endpoint, structured={"type": "json_schema", "schema": Answer}
        )
        invoke(model.to_langchain())

        response_format = body(captured[0])["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["schema"]["properties"] == {
            "text": {"title": "Text", "type": "string"}
        }

    def test_overrides_win(self, endpoint, captured):
        model = make_model(endpoint, temperature=0.3)
        invoke(model.to_langchain(temperature=0.9))

        assert body(captured[0])["temperature"] == 0.9

    def test_async_request_uses_v1_url(self, endpoint, captured):
        chat = make_model(endpoint, config={"api_version": "preview"}).to_langchain()

        async def run():
            try:
                await chat.ainvoke([HumanMessage(content="Hello")])
            finally:
                await chat.http_async_client.aclose()
                chat.http_client.close()

        asyncio.run(run())

        (request,) = captured
        base = endpoint.rstrip("/")
        assert str(request.url) == f"{base}/chat/completions?api-version=preview"


def ssl_context(client):
    # httpx exposes no public accessor for the verify setting of a built client.
    return client._transport._pool._ssl_context


@pytest.mark.filterwarnings("ignore:SSL verification is disabled")
def test_v1_uses_provider_timeout_and_ssl():
    model = make_model(
        V1_ENDPOINTS[0], config={"timeout": 42, "verify_ssl": False}
    )
    chat = model.to_langchain()
    try:
        for client in (chat.http_client, chat.http_async_client):
            assert client.timeout == httpx.Timeout(42)
            assert ssl_context(client).verify_mode == ssl.CERT_NONE
            assert ssl_context(client).check_hostname is False
    finally:
        chat.http_client.close()
        asyncio.run(chat.http_async_client.aclose())


def test_v1_verifies_ssl_by_default():
    chat = make_model(V1_ENDPOINTS[0]).to_langchain()
    try:
        for client in (chat.http_client, chat.http_async_client):
            assert ssl_context(client).verify_mode == ssl.CERT_REQUIRED
    finally:
        chat.http_client.close()
        asyncio.run(chat.http_async_client.aclose())


class TestV1ApiVersionOverride:
    """``to_langchain(api_version=...)`` works in v1 mode as in classic mode."""

    def test_override_reaches_the_query_string(self, captured):
        model = make_model(V1_ENDPOINTS[0], config={"api_version": "2025-01-01"})
        invoke(model.to_langchain(api_version="preview"))

        (request,) = captured
        assert request.url.params["api-version"] == "preview"
        assert "api_version" not in body(request)

    def test_override_without_instance_version(self, captured):
        invoke(make_model(V1_ENDPOINTS[0]).to_langchain(api_version="preview"))

        assert captured[0].url.params["api-version"] == "preview"

    def test_async_override_reaches_the_query_string(self, captured):
        chat = make_model(V1_ENDPOINTS[0]).to_langchain(api_version="preview")

        async def run():
            try:
                await chat.ainvoke([HumanMessage(content="Hello")])
            finally:
                await chat.http_async_client.aclose()
                chat.http_client.close()

        asyncio.run(run())

        assert captured[0].url.params["api-version"] == "preview"

    def test_none_override_drops_the_instance_version(self, captured):
        model = make_model(V1_ENDPOINTS[0], config={"api_version": "2025-01-01"})
        invoke(model.to_langchain(api_version=None))

        assert "api-version" not in captured[0].url.params

    def test_caller_default_query_is_kept(self, captured):
        model = make_model(V1_ENDPOINTS[0], config={"api_version": "2025-01-01"})
        invoke(model.to_langchain(default_query={"foo": "bar"}))

        params = captured[0].url.params
        assert params["foo"] == "bar"
        assert params["api-version"] == "2025-01-01"

    def test_override_beats_caller_default_query(self, captured):
        model = make_model(V1_ENDPOINTS[0])
        chat = model.to_langchain(
            api_version="preview", default_query={"api-version": "old"}
        )
        invoke(chat)

        assert captured[0].url.params["api-version"] == "preview"

    def test_classic_override_still_works(self, captured):
        model = make_model(CLASSIC_ENDPOINT, config={"api_version": "2024-10-21"})
        invoke(model.to_langchain(api_version="2025-01-01"))

        assert captured[0].url.params["api-version"] == "2025-01-01"


class TestClassicMode:
    def test_returns_azure_chat_openai_with_deployment_url(self, captured):
        model = make_model(CLASSIC_ENDPOINT, config={"api_version": "2024-10-21"})
        chat = model.to_langchain()

        assert isinstance(chat, AzureChatOpenAI)
        invoke(chat)

        (request,) = captured
        assert str(request.url) == (
            "https://res.openai.azure.com/openai/deployments/my-deployment/"
            "chat/completions?api-version=2024-10-21"
        )
        assert request.headers["api-key"] == "test-key"

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://res.openai.azure.com/openai/v1/proxy",
            "https://res.openai.azure.com/openai/v10",
        ],
    )
    def test_lookalike_endpoints_stay_classic(self, endpoint, captured):
        model = make_model(endpoint, config={"api_version": "2024-10-21"})
        chat = model.to_langchain()

        assert isinstance(chat, AzureChatOpenAI)
        invoke(chat)
        assert "/openai/deployments/my-deployment/" in captured[0].url.path
