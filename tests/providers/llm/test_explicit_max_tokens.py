"""Regression tests for explicit max_tokens=850 across providers (issue #490)."""

import asyncio
import dataclasses
import json
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import httpx
import pytest
from langchain_core.messages import HumanMessage

from esperanto import AIFactory
from esperanto.providers.llm.azure import AzureLanguageModel
from esperanto.providers.llm.groq import GroqLanguageModel
from esperanto.providers.llm.openai import OpenAILanguageModel
from esperanto.providers.llm.openai_compatible import OpenAICompatibleLanguageModel
from esperanto.providers.llm.perplexity import PerplexityLanguageModel

MESSAGES = [{"role": "user", "content": "hi"}]

PROVIDERS: List[Tuple[str, type, str, str, Dict[str, Any]]] = [
    (
        "groq",
        GroqLanguageModel,
        "llama-3.3-70b-versatile",
        "max_tokens",
        {"api_key": "test-key"},
    ),
    (
        "perplexity",
        PerplexityLanguageModel,
        "sonar",
        "max_tokens",
        {"api_key": "test-key"},
    ),
    (
        "openai",
        OpenAILanguageModel,
        "o1-preview",
        "max_completion_tokens",
        {"api_key": "test-key"},
    ),
    (
        "azure",
        AzureLanguageModel,
        "o1-preview",
        "max_completion_tokens",
        {
            "api_key": "test-key",
            "config": {
                "azure_endpoint": "https://example.openai.azure.com",
                "api_version": "2024-12-01-preview",
            },
        },
    ),
    (
        "openai-compatible",
        OpenAICompatibleLanguageModel,
        "o1-preview",
        "max_completion_tokens",
        {"api_key": "test-key", "base_url": "https://example.invalid/v1"},
    ),
]


def _make_response(model_name: str, stream: bool) -> httpx.Response:
    if stream:
        body = (
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            f'"model":"{model_name}","choices":[{{"index":0,"delta":{{"content":"ok"}},'
            '"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body.encode("utf-8"),
        )
    return httpx.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _attach_transport(model: Any, captured: List[Dict[str, Any]], model_name: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured.append(payload)
        return _make_response(model_name, bool(payload.get("stream")))

    transport = httpx.MockTransport(handler)
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)


def _build_model(
    mode: str,
    provider_name: str,
    cls: type,
    model_name: str,
    kwargs: Dict[str, Any],
    max_tokens: Optional[int],
) -> Any:
    cfg = dict(kwargs.get("config") or {})
    if "api_key" in kwargs:
        cfg["api_key"] = kwargs["api_key"]
    if "base_url" in kwargs:
        cfg["base_url"] = kwargs["base_url"]
    if mode == "omitted":
        return AIFactory.create_language(provider_name, model_name, config=cfg)
    if mode == "config":
        cfg["max_tokens"] = max_tokens
        return AIFactory.create_language(provider_name, model_name, config=cfg)
    return cls(model_name=model_name, max_tokens=max_tokens, **kwargs)


@pytest.mark.parametrize("provider_name,cls,model_name,limit_key,extra", PROVIDERS)
@pytest.mark.parametrize("mode", ["omitted", "config", "constructor"])
def test_explicit_850_sent_across_sync_async_and_streaming(
    provider_name: str,
    cls: type,
    model_name: str,
    limit_key: str,
    extra: Dict[str, Any],
    mode: str,
) -> None:
    expected = None if mode == "omitted" else 850
    model = _build_model(mode, provider_name, cls, model_name, extra, 850)
    captured: List[Dict[str, Any]] = []
    _attach_transport(model, captured, model_name)
    try:
        model.chat_complete(MESSAGES)
        list(model.chat_complete(MESSAGES, stream=True))

        async def _run_async() -> None:
            await model.achat_complete(MESSAGES)
            stream = await model.achat_complete(MESSAGES, stream=True)
            async for _ in stream:
                pass

        asyncio.run(_run_async())
    finally:
        model.close()
        asyncio.run(model.aclose())

    assert len(captured) == 4
    for payload in captured:
        if expected is None:
            assert "max_tokens" not in payload
            assert "max_completion_tokens" not in payload
        else:
            assert payload.get(limit_key) == expected


@pytest.mark.parametrize("provider_name,cls,model_name,limit_key,extra", PROVIDERS)
@pytest.mark.parametrize("mode", ["omitted", "config", "constructor"])
def test_explicit_850_to_langchain(
    provider_name: str,
    cls: type,
    model_name: str,
    limit_key: str,
    extra: Dict[str, Any],
    mode: str,
) -> None:
    model = _build_model(mode, provider_name, cls, model_name, extra, 850)
    try:
        if provider_name == "groq":
            with patch("langchain_groq.ChatGroq") as mock_chat:
                model.to_langchain()
                assert mock_chat.call_args[1][limit_key] == 850
            return
        chat = model.to_langchain()
        try:
            payload = chat._get_request_payload([HumanMessage(content="hi")])
        finally:
            chat.http_client.close()
            asyncio.run(chat.http_async_client.aclose())
    finally:
        model.close()
        asyncio.run(model.aclose())

    if provider_name == "azure" and mode == "omitted":
        assert "max_tokens" not in payload
        assert "max_completion_tokens" not in payload
    elif provider_name == "perplexity":
        # langchain-openai maps ChatOpenAI(max_tokens=850) to max_completion_tokens
        # or max_tokens depending on version; check the configured model limit directly.
        assert chat.max_tokens == 850
    else:
        assert payload.get(limit_key) == 850


@pytest.mark.parametrize("provider_name,cls,model_name,limit_key,extra", PROVIDERS)
def test_post_creation_max_tokens_850_is_sent(
    provider_name: str,
    cls: type,
    model_name: str,
    limit_key: str,
    extra: Dict[str, Any],
) -> None:
    model = _build_model("omitted", provider_name, cls, model_name, extra, 850)
    model.max_tokens = 850
    captured: List[Dict[str, Any]] = []
    _attach_transport(model, captured, model_name)
    try:
        model.chat_complete(MESSAGES)
    finally:
        model.close()
        asyncio.run(model.aclose())

    assert len(captured) == 1
    assert captured[0].get(limit_key) == 850


@pytest.mark.parametrize("provider_name,cls,model_name,limit_key,extra", PROVIDERS)
@pytest.mark.parametrize("mode", ["omitted", "constructor"])
def test_dataclasses_replace_preserves_max_tokens_explicitness(
    provider_name: str,
    cls: type,
    model_name: str,
    limit_key: str,
    extra: Dict[str, Any],
    mode: str,
) -> None:
    model = _build_model(mode, provider_name, cls, model_name, extra, 850)
    replaced = dataclasses.replace(model, temperature=0.1)
    captured: List[Dict[str, Any]] = []
    _attach_transport(replaced, captured, model_name)
    try:
        replaced.chat_complete(MESSAGES)
    finally:
        replaced.close()
        asyncio.run(replaced.aclose())
        model.close()
        asyncio.run(model.aclose())

    assert len(captured) == 1
    if mode == "omitted":
        assert "max_tokens" not in captured[0]
        assert "max_completion_tokens" not in captured[0]
    else:
        assert captured[0].get(limit_key) == 850
