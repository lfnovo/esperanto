"""Offline GPT-6 request regressions, adapted from the downstream compatibility tests."""

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import HumanMessage

from esperanto.providers.llm.openai import OpenAILanguageModel
from esperanto.providers.llm.openai_compatible import OpenAICompatibleLanguageModel

from .fake_stream import openai_events, serve

# These exercise model-name matching; they do not assert API model availability.
GPT6_MODEL_NAMES = [
    "gpt-6",
    "gpt-6-luna",
    "gpt-6-sol",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.2-sol",
    "gpt-6-luna-2026-11-17",
]
PROVIDERS = [OpenAILanguageModel, OpenAICompatibleLanguageModel]


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    """Fail before either httpx transport can make an external request."""

    def fail_send(*args, **kwargs):
        pytest.fail("Network is forbidden in GPT-6 regression tests")

    async def fail_async_send(*args, **kwargs):
        pytest.fail("Network is forbidden in GPT-6 regression tests")

    # Patch the network transports, not Client.send, so tests can still use
    # httpx.MockTransport to fake streaming responses.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail_send)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", fail_async_send)


@pytest.fixture
def model_factory():
    models = []

    def make_model(name="gpt-6-luna", provider=OpenAILanguageModel, **kwargs):
        model = provider(
            model_name=name,
            api_key="offline-placeholder-not-a-real-key",
            base_url="https://offline.invalid/v1",
            **kwargs,
        )
        models.append(model)
        return model

    yield make_model
    for model in models:
        model.close()
        asyncio.run(model.aclose())


def langchain_payload(model):
    """Inspect the real LangChain request builder without invoking a model."""
    chat = model.to_langchain()
    try:
        return chat._get_request_payload([HumanMessage(content="Offline check")])
    finally:
        chat.http_client.close()
        asyncio.run(chat.http_async_client.aclose())


def assert_reasoning_payload(payload, limit):
    for key in ("temperature", "top_p", "max_tokens"):
        assert key not in payload
    assert payload["max_completion_tokens"] == limit


@pytest.mark.parametrize("model_name", GPT6_MODEL_NAMES)
def test_native_gpt6_converts_limit_and_drops_sampling(model_factory, model_name):
    model = model_factory(model_name, temperature=0.4, top_p=0.8)
    assert_reasoning_payload(model._get_api_kwargs(max_tokens=512), 512)


def test_native_gpt6_default_does_not_limit_reasoning_to_850_tokens(model_factory):
    payload = model_factory()._get_api_kwargs()
    for key in ("max_tokens", "max_completion_tokens", "temperature", "top_p"):
        assert key not in payload


def test_native_gpt6_explicit_850_token_limit_is_preserved(model_factory):
    assert_reasoning_payload(model_factory()._get_api_kwargs(max_tokens=850), 850)


def test_native_gpt6_instance_limit_is_preserved(model_factory):
    assert_reasoning_payload(model_factory(max_tokens=8192)._get_api_kwargs(), 8192)


def test_native_gpt6_call_overrides_do_not_reintroduce_sampling(model_factory):
    model = model_factory(max_tokens=8192, temperature=0.4, top_p=0.8)
    payload = model._get_api_kwargs(max_tokens=512, temperature=0.2, top_p=0.5)
    assert_reasoning_payload(payload, 512)


@pytest.mark.parametrize("model_name", GPT6_MODEL_NAMES)
def test_langchain_gpt6_request_omits_sampling(model_factory, model_name):
    model = model_factory(model_name, max_tokens=8192, temperature=0.4, top_p=0.8)
    payload = langchain_payload(model)
    assert_reasoning_payload(payload, 8192)
    assert payload["model"] == model_name


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("structured_type", ["json", "json_object"])
def test_gpt6_preserves_json_response_format(model_factory, provider, structured_type):
    model = model_factory(
        provider=provider, max_tokens=8192, structured={"type": structured_type}
    )
    for payload in (model._get_api_kwargs(), langchain_payload(model)):
        assert_reasoning_payload(payload, 8192)
        assert payload["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("model_name", ["gpt-4.1-mini", "gpt-60", "gpt-6custom"])
def test_non_gpt6_models_keep_sampling(model_factory, model_name):
    model = model_factory(model_name, max_tokens=512, temperature=0.4, top_p=0.8)
    native = model._get_api_kwargs()
    assert native["max_tokens"] == 512
    assert "max_completion_tokens" not in native
    for payload in (native, langchain_payload(model)):
        assert payload["temperature"] == 0.4
        assert payload["top_p"] == 0.8


@pytest.mark.parametrize("model_name", ["o1-mini", "o3-mini", "o4-mini", "gpt-5"])
def test_existing_reasoning_models_keep_parameter_handling(model_factory, model_name):
    model = model_factory(model_name, max_tokens=512, temperature=0.4, top_p=0.8)
    assert_reasoning_payload(model._get_api_kwargs(), 512)
    payload = langchain_payload(model)
    assert "max_tokens" not in payload
    assert payload["max_completion_tokens"] == 512
    assert payload["temperature"] == 1
    assert "top_p" not in payload


def test_gpt6_model_name_from_config_is_used(model_factory):
    model = model_factory(
        "gpt-4.1-mini", config={"model_name": "gpt-6.2-sol", "max_tokens": 512}
    )
    assert_reasoning_payload(model._get_api_kwargs(), 512)
    payload = langchain_payload(model)
    assert_reasoning_payload(payload, 512)
    assert payload["model"] == "gpt-6.2-sol"


@pytest.fixture
def chat_messages():
    return [
        {"role": "system", "content": "Follow the system instruction."},
        {"role": "developer", "content": "Follow the developer instruction."},
        {"role": "user", "content": "Hello"},
    ]


@pytest.fixture
def chat_response():
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-offline",
            "created": 0,
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello"},
                    "finish_reason": "stop",
                }
            ],
        },
    )


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("stream", [False, True])
def test_gpt6_sync_payload_preserves_roles(
    model_factory, monkeypatch, provider, stream, chat_messages, chat_response
):
    """Parameter filtering must not apply the older system-to-user workaround."""
    model = model_factory(provider=provider)
    original_messages = deepcopy(chat_messages)

    if stream:
        server = serve(model, openai_events(["ok"]))
        list(model.chat_complete(
            chat_messages, stream=True, max_tokens=512, temperature=0.4, top_p=0.8
        ))
        payload = server.payload
    else:
        post = Mock(return_value=chat_response)
        monkeypatch.setattr(model.client, "post", post)
        model.chat_complete(
            chat_messages, stream=False, max_tokens=512, temperature=0.4, top_p=0.8
        )
        post.assert_called_once()
        payload = post.call_args.kwargs["json"]
    assert_reasoning_payload(payload, 512)
    assert payload["model"] == "gpt-6-luna"
    assert payload["stream"] is stream
    assert payload["messages"] == original_messages
    assert chat_messages == original_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("stream", [False, True])
async def test_gpt6_async_payload_preserves_roles(
    model_factory, monkeypatch, provider, stream, chat_messages, chat_response
):
    model = model_factory(provider=provider)
    original_messages = deepcopy(chat_messages)

    if stream:
        server = serve(model, openai_events(["ok"]))
        gen = await model.achat_complete(
            chat_messages, stream=True, max_tokens=512, temperature=0.4, top_p=0.8
        )
        [chunk async for chunk in gen]
        payload = server.payload
    else:
        post = AsyncMock(return_value=chat_response)
        monkeypatch.setattr(model.async_client, "post", post)
        await model.achat_complete(
            chat_messages, stream=False, max_tokens=512, temperature=0.4, top_p=0.8
        )
        post.assert_awaited_once()
        payload = post.call_args.kwargs["json"]
    assert_reasoning_payload(payload, 512)
    assert payload["model"] == "gpt-6-luna"
    assert payload["stream"] is stream
    assert payload["messages"] == original_messages
    assert chat_messages == original_messages
