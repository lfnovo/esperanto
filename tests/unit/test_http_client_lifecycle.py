"""Regression tests for provider HTTP-client allocation and ownership."""

import asyncio
import gc
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from esperanto import AIFactory


def make_model(**config):
    return AIFactory.create_language(
        "openai", "gpt-4o-mini", config={"api_key": "test-key", **config}
    )


def response(request):
    return httpx.Response(
        200,
        request=request,
        json={
            "id": "test",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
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


@pytest.mark.asyncio
async def test_real_calls_allocate_only_the_used_client():
    sync_type, async_type = httpx.Client, httpx.AsyncClient
    sync_calls, async_calls = [], []

    def sync_client(**kwargs):
        sync_calls.append(kwargs)
        return sync_type(transport=httpx.MockTransport(response), **kwargs)

    def async_client(**kwargs):
        async_calls.append(kwargs)
        return async_type(transport=httpx.MockTransport(response), **kwargs)

    with patch("httpx.Client", side_effect=sync_client), patch(
        "httpx.AsyncClient", side_effect=async_client
    ):
        model = make_model(timeout=17)
        assert sync_calls == []
        assert async_calls == []
        messages = [{"role": "user", "content": "hello"}]
        assert model.chat_complete(messages).choices[0].message.content == "ok"
        assert len(sync_calls) == 1
        assert async_calls == []
        assert sync_calls[0]["timeout"] == 17
        assert sync_calls[0]["verify"] is True
        assert (await model.achat_complete(messages)).choices[0].message.content == "ok"
        assert len(sync_calls) == len(async_calls) == 1
        assert async_calls[0]["timeout"] == 17
        assert async_calls[0]["verify"] is True
        sync, async_ = model.client, model.async_client
        await model.aclose()
        assert sync.is_closed and async_.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("use_sync,use_async", [(True, False), (False, True), (True, True)])
async def test_async_context_closes_every_created_client(use_sync, use_async):
    model = make_model()
    sync = async_ = None
    async with model:
        if use_sync:
            sync = model.client
        if use_async:
            async_ = model.async_client
    if sync is not None:
        assert sync.is_closed
    if async_ is not None:
        assert async_.is_closed
    assert model.__dict__.get("_client") is sync
    assert model.__dict__.get("_async_client") is async_


@pytest.mark.asyncio
async def test_close_warns_about_async_and_aclose_closes_both():
    model = make_model()
    sync, async_ = model.client, model.async_client
    with pytest.warns(ResourceWarning, match="aclose|async with"):
        model.close()
    assert sync.is_closed and not async_.is_closed
    await model.aclose()
    assert sync.is_closed and async_.is_closed


@pytest.mark.asyncio
async def test_empty_cleanup_does_not_create_clients():
    model = make_model()
    with patch("httpx.Client") as sync, patch("httpx.AsyncClient") as async_:
        model.close()
        await model.aclose()
        sync.assert_not_called()
        async_.assert_not_called()


def test_lazy_client_uses_current_timeout_and_ssl_settings():
    model = make_model(timeout=17, verify_ssl=True)
    model._config["timeout"] = 29
    model._config["verify_ssl"] = False
    real_client = httpx.Client
    with patch("httpx.Client", wraps=real_client) as constructor:
        with pytest.warns(UserWarning, match="SSL verification is disabled"):
            client = model.client
        assert constructor.call_args.kwargs == {"timeout": 29.0, "verify": False}
    model.close()
    assert client.is_closed


def test_failed_client_creation_can_be_retried():
    model = make_model()
    real_client = httpx.Client
    with patch("httpx.Client", side_effect=[RuntimeError("cannot create"), real_client()]) as factory:
        with pytest.raises(RuntimeError, match="cannot create"):
            _ = model.client
        client = model.client
        assert factory.call_count == 2
    model.close()
    assert client.is_closed


def test_explicit_sync_close_propagates_errors():
    model = make_model()
    sync = MagicMock(spec=httpx.Client)
    sync.is_closed = False
    sync.close.side_effect = RuntimeError("sync close failed")
    model.client = sync
    with pytest.raises(RuntimeError, match="sync close failed"):
        model.close()
    sync.close.side_effect = None
    sync.is_closed = True


@pytest.mark.asyncio
async def test_explicit_close_errors_are_not_swallowed_and_both_are_attempted():
    model = make_model()
    sync = MagicMock(spec=httpx.Client)
    sync.is_closed = False
    sync.close.side_effect = RuntimeError("sync close failed")
    async_ = MagicMock(spec=httpx.AsyncClient)
    async_.is_closed = False
    async_.aclose = AsyncMock()
    model.client, model.async_client = sync, async_
    with pytest.raises(RuntimeError, match="sync close failed"):
        await model.aclose()
    async_.aclose.assert_awaited_once()
    sync.close.side_effect = None
    sync.is_closed = True
    async_.is_closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("async close failed"), asyncio.CancelledError()])
async def test_async_close_failure_or_cancellation_still_closes_sync(error):
    model = make_model()
    sync = MagicMock(spec=httpx.Client)
    sync.is_closed = False
    async_ = MagicMock(spec=httpx.AsyncClient)
    async_.is_closed = False
    async_.aclose = AsyncMock(side_effect=error)
    model.client, model.async_client = sync, async_
    with pytest.raises(type(error)):
        await model.aclose()
    sync.close.assert_called_once_with()
    sync.is_closed = True
    async_.is_closed = True


@pytest.mark.asyncio
async def test_failed_langchain_pair_construction_closes_first_client_and_retries():
    model = make_model()
    real_client = httpx.Client
    first = real_client()
    with patch("httpx.Client", side_effect=[first, real_client()]), patch(
        "httpx.AsyncClient", side_effect=[RuntimeError("cannot create"), httpx.AsyncClient()]
    ):
        with pytest.raises(RuntimeError, match="cannot create"):
            model._create_langchain_http_clients()
        assert first.is_closed
        sync, async_ = model._create_langchain_http_clients()
    sync.close()
    await async_.aclose()


def test_simultaneous_first_access_creates_one_client():
    model = make_model()
    real_client = httpx.Client
    construction_started = threading.Event()
    allow_construction = threading.Event()
    clients = []

    def build_client(**kwargs):
        construction_started.set()
        assert allow_construction.wait(5)
        client = real_client(**kwargs)
        clients.append(client)
        return client

    with patch("httpx.Client", side_effect=build_client):
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(lambda: model.client)
            assert construction_started.wait(5)
            second = pool.submit(lambda: model.client)
            allow_construction.set()
            assert first.result(timeout=10) is second.result(timeout=10)
    assert len(clients) == 1
    model.close()


@pytest.mark.asyncio
async def test_replaced_clients_are_used_for_real_requests():
    model = make_model()
    sync = httpx.Client(transport=httpx.MockTransport(response))
    async_ = httpx.AsyncClient(transport=httpx.MockTransport(response))
    model.client, model.async_client = sync, async_
    messages = [{"role": "user", "content": "hello"}]
    assert model.chat_complete(messages).choices[0].message.content == "ok"
    assert (await model.achat_complete(messages)).choices[0].message.content == "ok"
    await model.aclose()
    assert sync.is_closed and async_.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_context", [False, True], ids=["close", "with"])
@pytest.mark.parametrize("async_context", [False, True], ids=["aclose", "async-with"])
async def test_shared_injected_clients_follow_cleanup_paths(sync_context, async_context):
    first, second = make_model(), make_model()
    sync = httpx.Client(transport=httpx.MockTransport(response))
    async_ = httpx.AsyncClient(transport=httpx.MockTransport(response))
    first.client = second.client = sync
    first.async_client = second.async_client = async_

    with pytest.warns(ResourceWarning, match="aclose|async with"):
        if sync_context:
            with first:
                pass
        else:
            first.close()
    assert second.client is sync and sync.is_closed
    assert second.async_client is async_ and not async_.is_closed

    if async_context:
        async with second:
            pass
    else:
        await second.aclose()
    assert first.async_client is async_ and async_.is_closed


@pytest.mark.asyncio
async def test_replacing_injected_clients_does_not_close_the_previous_pair():
    model = make_model()
    previous_sync = httpx.Client(transport=httpx.MockTransport(response))
    previous_async = httpx.AsyncClient(transport=httpx.MockTransport(response))
    sync = httpx.Client(transport=httpx.MockTransport(response))
    async_ = httpx.AsyncClient(transport=httpx.MockTransport(response))
    try:
        model.client, model.async_client = previous_sync, previous_async
        model.client, model.async_client = sync, async_
        await model.aclose()
        assert sync.is_closed and async_.is_closed
        assert not previous_sync.is_closed and not previous_async.is_closed
    finally:
        await model.aclose()
        previous_sync.close()
        await previous_async.aclose()


@pytest.mark.asyncio
async def test_mixed_context_closes_real_pooled_connections(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    closed = asyncio.Queue()
    body = json.dumps(
        {
            "id": "test",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode()

    async def serve(reader, writer):
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            length = next(
                int(line.split(b":", 1)[1].strip())
                for line in headers.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            )
            await reader.readexactly(length)
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                + str(len(body)).encode() + b"\r\n\r\n" + body
            )
            await writer.drain()
            await reader.read()
            await closed.put(True)
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    model = make_model(base_url=f"http://127.0.0.1:{port}/v1")
    try:
        async with model:
            messages = [{"role": "user", "content": "hello"}]
            sync_response = await asyncio.to_thread(model.chat_complete, messages)
            async_response = await model.achat_complete(messages)
            assert sync_response.choices[0].message.content == "ok"
            assert async_response.choices[0].message.content == "ok"
        await asyncio.wait_for(closed.get(), 2)
        await asyncio.wait_for(closed.get(), 2)
    finally:
        model.close()
        await model.aclose()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,config",
    [
        ("openai", {}),
        ("azure", {"azure_endpoint": "https://example.invalid", "api_version": "2024-02-01"}),
        ("groq", {}),
        ("openai-compatible", {"base_url": "https://example.invalid/v1"}),
        ("openrouter", {}),
        ("perplexity", {}),
    ],
)
async def test_langchain_pair_is_reused_and_outlives_provider(monkeypatch, provider, config):
    model = AIFactory.create_language(provider, "test-model", config={"api_key": "test-key", **config})
    chat = MagicMock()
    openai_module = ModuleType("langchain_openai")
    openai_module.ChatOpenAI = chat
    openai_module.AzureChatOpenAI = chat
    groq_module = ModuleType("langchain_groq")
    groq_module.ChatGroq = chat
    monkeypatch.setitem(sys.modules, "langchain_openai", openai_module)
    monkeypatch.setitem(sys.modules, "langchain_groq", groq_module)
    model.to_langchain()
    model.to_langchain()
    first, second = (call.kwargs for call in chat.call_args_list)
    assert first["http_client"] is second["http_client"]
    assert first["http_async_client"] is second["http_async_client"]
    await model.aclose()
    del model
    gc.collect()
    assert not first["http_client"].is_closed
    assert not first["http_async_client"].is_closed
    first["http_client"].close()
    await first["http_async_client"].aclose()
