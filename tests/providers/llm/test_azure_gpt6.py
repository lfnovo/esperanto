"""Offline request tests for Azure deployments named after GPT-6 models."""

import asyncio
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from esperanto.providers.llm.azure import AzureLanguageModel


def make_model(deployment="gpt-6-luna", **kwargs):
    return AzureLanguageModel(
        model_name=deployment,
        api_key="test-key",
        base_url="https://offline.invalid",
        config={"api_version": "2024-10-21"},
        temperature=0.4,
        top_p=0.8,
        **kwargs,
    )


@pytest.fixture
def azure_model():
    with patch("httpx.Client"), patch("httpx.AsyncClient"):
        yield make_model


@pytest.mark.parametrize("deployment", ["gpt-6", "gpt-6-luna", "gpt-6.1", "GPT-6-Sol"])
def test_native_gpt6_omits_sampling_and_converts_limit(azure_model, deployment):
    model = azure_model(deployment, max_tokens=512)
    payload = model._get_api_kwargs(temperature=0.2, top_p=0.5)
    assert payload["model"] == deployment
    assert payload["max_completion_tokens"] == 512
    for key in ("max_tokens", "temperature", "top_p"):
        assert key not in payload


def test_native_gpt6_only_omits_inherited_850(azure_model):
    model = azure_model()
    defaults = model._get_api_kwargs()
    for key in ("max_tokens", "max_completion_tokens", "temperature", "top_p"):
        assert key not in defaults
    assert model._get_api_kwargs(max_tokens=850)["max_completion_tokens"] == 850


@pytest.mark.parametrize("deployment", ["gpt-60", "gpt-6custom", "prod-chat"])
def test_unrelated_deployments_keep_sampling(azure_model, deployment):
    model = azure_model(deployment, max_tokens=512)
    with patch("langchain_openai.AzureChatOpenAI") as chat:
        model.to_langchain()
    for kwargs in (model._get_api_kwargs(), chat.call_args.kwargs):
        assert kwargs["max_tokens"] == 512
        assert kwargs["temperature"] == 0.4
        assert kwargs["top_p"] == 0.8


@pytest.mark.parametrize("overrides", [{}, {"temperature": 0.2, "top_p": 0.5}])
def test_langchain_gpt6_disables_sampling(azure_model, overrides):
    model = azure_model(max_tokens=512)
    with patch("langchain_openai.AzureChatOpenAI") as chat:
        model.to_langchain(**overrides)
    kwargs = chat.call_args.kwargs
    assert kwargs["azure_deployment"] == "gpt-6-luna"
    assert kwargs["temperature"] is None
    assert kwargs["top_p"] is None
    assert "max_tokens" not in kwargs
    assert kwargs["max_completion_tokens"] == 512
    assert "max_completion_tokens" not in kwargs.get("model_kwargs", {})


# The model sets sampling values, which Esperanto reports dropping (#489).
@pytest.mark.filterwarnings("ignore:Model .* is handled as a reasoning model")
@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize(
    "config, overrides, expected_limit",
    [
        ({}, {}, None),
        ({"max_tokens": 512}, {}, 512),
        ({"max_tokens": 512}, {"max_tokens": 300}, 300),
        ({"max_tokens": 512}, {"max_tokens": 850}, 850),
        ({"max_tokens": 512}, {"max_tokens": 300, "max_completion_tokens": 400}, 400),
    ],
)
def test_langchain_gpt6_request_payload(config, overrides, expected_limit):
    """Check the real LangChain request builder without sending a request."""
    model = make_model(**config)
    try:
        chat = model.to_langchain(**overrides)
    finally:
        model.close()
        asyncio.run(model.aclose())
    try:
        payload = chat._get_request_payload([HumanMessage(content="Offline check")])
    finally:
        chat.http_client.close()
        asyncio.run(chat.http_async_client.aclose())
    for key in ("temperature", "top_p", "max_tokens"):
        assert key not in payload
    if expected_limit is None:
        assert "max_completion_tokens" not in payload
    else:
        assert payload["max_completion_tokens"] == expected_limit


@pytest.mark.parametrize("deployment", ["o1", "o3-mini", "o4-mini", "gpt-5"])
def test_langchain_legacy_reasoning_keeps_temperature(azure_model, deployment):
    with patch("langchain_openai.AzureChatOpenAI") as chat:
        azure_model(deployment).to_langchain()
    assert chat.call_args.kwargs["temperature"] == 1
    assert "top_p" not in chat.call_args.kwargs
