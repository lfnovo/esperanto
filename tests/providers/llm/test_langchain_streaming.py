"""The converted model streams when the caller asks it to (#550).

LangChain reads an explicit ``streaming=False`` as "never stream", so passing
Esperanto's default made ``.stream()`` return the whole answer in one chunk.
These tests run the real LangChain clients against a local server.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import pytest_asyncio

from esperanto import AIFactory

PIECES = ['{"count"', ": ", "3}"]
ANSWER = "".join(PIECES)
USAGE = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}


def _reply(body):
    """Build the content type and body of the answer to a chat request.

    As the real API does, a stream has usage only when the request asks for it.
    """
    common = {"id": "chatcmpl-1", "created": 1, "model": "test-model"}
    if not body.get("stream"):
        message = {"role": "assistant", "content": ANSWER}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        answer = {
            **common,
            "object": "chat.completion",
            "choices": [choice],
            "usage": USAGE,
        }
        return "application/json", json.dumps(answer).encode()

    deltas = [{"role": "assistant", "content": ""}]
    deltas += [{"content": piece} for piece in PIECES]
    choices = [{"index": 0, "delta": d, "finish_reason": None} for d in deltas]
    choices.append({"index": 0, "delta": {}, "finish_reason": "stop"})
    chunks = [{"choices": [choice]} for choice in choices]
    if (body.get("stream_options") or {}).get("include_usage"):
        chunks.append({"choices": [], "usage": USAGE})
    events = [
        json.dumps({**common, "object": "chat.completion.chunk", **chunk})
        for chunk in chunks
    ]
    payload = "".join(f"data: {event}\n\n" for event in [*events, "[DONE]"])
    return "text/event-stream", payload.encode()


class _ChatHandler(BaseHTTPRequestHandler):
    """Answers as SSE when the request has ``stream: true``, as JSON otherwise."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        content_type, data = _reply(body)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
    httpd.requests = []
    thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


# The six adapters, with both Azure modes and one profile.
PROVIDERS = [
    pytest.param("openai", "gpt-4o", "/v1", id="openai"),
    pytest.param("azure", "my-deployment", "", id="azure-classic"),
    pytest.param("azure", "my-deployment", "/openai/v1", id="azure-v1"),
    pytest.param("groq", "llama-3.3-70b-versatile", "/openai/v1", id="groq"),
    pytest.param("openrouter", "openai/gpt-4o", "/v1", id="openrouter"),
    pytest.param("perplexity", "sonar", "/v1", id="perplexity"),
    pytest.param("openai-compatible", "some-model", "/v1", id="openai-compatible"),
    pytest.param("deepseek", "deepseek-chat", "/v1", id="profile"),
]


@pytest_asyncio.fixture
async def create_chat(server, monkeypatch):
    """Return a function that builds the converted model, and close its clients."""
    for name in (
        "OPENAI_BASE_URL",
        "OPENAI_API_VERSION",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_API_VERSION_LLM",
        "ESPERANTO_LLM_TIMEOUT",
        "ESPERANTO_SSL_VERIFY",
        "ESPERANTO_SSL_CA_BUNDLE",
    ):
        monkeypatch.delenv(name, raising=False)
    # Keep the calls on localhost, whatever the host sets.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    chats = []

    def create(provider, model_name, path, langchain_kwargs=None, **config):
        url = f"http://127.0.0.1:{server.server_port}{path}"
        config["api_key"] = "test-key"
        if provider == "azure":
            config["azure_endpoint"] = url
            if not path:
                config["api_version"] = "2024-10-21"
        else:
            config["base_url"] = url
        model = AIFactory.create_language(provider, model_name, config=config)
        chat = model.to_langchain(**(langchain_kwargs or {}))
        chats.append(chat)
        return chat

    yield create
    for chat in chats:
        chat.http_client.close()
        await chat.http_async_client.aclose()


def _text_chunks(chunks):
    return [chunk.content for chunk in chunks if chunk.content]


# None and False are what a caller passes for "off"; {} is the default.
NOT_STREAMING = [
    pytest.param({}, id="default"),
    pytest.param({"streaming": False}, id="false"),
    pytest.param({"streaming": None}, id="none"),
]


@pytest.mark.parametrize("config", NOT_STREAMING)
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
def test_stream_returns_every_chunk(server, create_chat, provider, model_name, path, config):
    chat = create_chat(provider, model_name, path, **config)

    assert _text_chunks(chat.stream("Count")) == PIECES
    assert server.requests[-1]["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("config", NOT_STREAMING)
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
async def test_astream_returns_every_chunk(
    server, create_chat, provider, model_name, path, config
):
    chat = create_chat(provider, model_name, path, **config)

    assert _text_chunks([chunk async for chunk in chat.astream("Count")]) == PIECES
    assert server.requests[-1]["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
async def test_invoke_does_not_stream_by_default(
    server, create_chat, provider, model_name, path
):
    chat = create_chat(provider, model_name, path)

    assert chat.invoke("Count").content == ANSWER
    assert (await chat.ainvoke("Count")).content == ANSWER
    assert [bool(body.get("stream")) for body in server.requests] == [False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
async def test_streaming_true_reaches_langchain(
    server, create_chat, provider, model_name, path
):
    chat = create_chat(provider, model_name, path, streaming=True)

    assert chat.streaming is True
    assert chat.invoke("Count").content == ANSWER
    assert (await chat.ainvoke("Count")).content == ANSWER
    assert [body.get("stream") for body in server.requests] == [True, True]


STRUCTURED = [
    pytest.param({"type": "json"}, id="json"),
    pytest.param(
        {
            "type": "json_schema",
            "schema": {
                "title": "Count",
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
        },
        id="schema",
    ),
]


@pytest.mark.parametrize("structured", STRUCTURED)
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
def test_stream_with_structured_output(
    server, create_chat, provider, model_name, path, structured
):
    """LangChain streams through another SDK method when response_format is set."""
    chat = create_chat(provider, model_name, path, structured=structured)

    assert _text_chunks(chat.stream("Count")) == PIECES
    assert server.requests[-1]["stream"] is True


@pytest.mark.parametrize("path", ["", "/openai/v1"])
def test_azure_streaming_override_still_disables_streaming(server, create_chat, path):
    """An override of to_langchain() goes to LangChain as it is, False included."""
    chat = create_chat(
        "azure", "my-deployment", path, langchain_kwargs={"streaming": False}
    )

    assert _text_chunks(chat.stream("Count")) == [ANSWER]
    assert not server.requests[-1].get("stream")


def _merge(chunks):
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged += chunk
    return merged


def _tokens(message):
    usage = message.usage_metadata
    return usage and (usage["input_tokens"], usage["output_tokens"])


@pytest.mark.parametrize("path", ["", "/openai/v1"])
async def test_azure_stream_includes_usage(server, create_chat, path):
    chat = create_chat("azure", "my-deployment", path)

    assert _tokens(_merge(list(chat.stream("Count")))) == (5, 3)
    assert _tokens(_merge([chunk async for chunk in chat.astream("Count")])) == (5, 3)
    for body in server.requests:
        assert body["stream_options"] == {"include_usage": True}


def test_azure_stream_usage_override_wins(server, create_chat):
    chat = create_chat(
        "azure", "my-deployment", "", langchain_kwargs={"stream_usage": False}
    )

    assert _tokens(_merge(list(chat.stream("Count")))) is None
    assert "stream_options" not in server.requests[-1]


@pytest.mark.parametrize(
    "provider,model_name,base_url,expected_host",
    [
        ("openai", "gpt-4o", None, "api.openai.com"),
        ("openai", "gpt-4o", "https://api.openai.com/v1/", "api.openai.com"),
        ("openai", "gpt-4o", "https://eu.api.openai.com/v1", "eu.api.openai.com"),
        ("xai", "grok-4.5", None, "api.x.ai"),
        ("xai", "grok-4.5", "https://api.x.ai/v1/", "api.x.ai"),
        ("xai", "grok-4.5", "https://eu-west-1.api.x.ai/v1", "eu-west-1.api.x.ai"),
        ("minimax", "MiniMax-M3", None, "api.minimax.io"),
    ],
)
async def test_official_endpoint_stream_includes_usage(
    monkeypatch, provider, model_name, base_url, expected_host
):
    for name in ("OPENAI_BASE_URL", "XAI_BASE_URL", "MINIMAX_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    requests = []

    def answer(request):
        body = json.loads(request.content)
        requests.append((request.url.host, body))
        content_type, data = _reply(body)
        return httpx.Response(200, headers={"Content-Type": content_type}, content=data)

    transport = httpx.MockTransport(answer)
    config = {"api_key": "test-key"}
    if base_url:
        config["base_url"] = base_url
    model = AIFactory.create_language(provider, model_name, config=config)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(
                model,
                "_create_langchain_http_clients",
                lambda: (sync_client, async_client),
            )
            chat = model.to_langchain()

            assert _tokens(_merge(list(chat.stream("Count")))) == (5, 3)
            chunks = [chunk async for chunk in chat.astream("Count")]
            assert _tokens(_merge(chunks)) == (5, 3)

    assert len(requests) == 2
    for host, body in requests:
        assert host == expected_host
        assert body["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    "provider,model_name,path",
    [
        *(p for p in PROVIDERS if p.values[0] != "azure"),
        pytest.param("xai", "grok-4.5", "/v1", id="xai"),
        pytest.param("minimax", "MiniMax-M3", "/v1", id="minimax"),
    ],
)
def test_other_endpoints_are_not_asked_for_usage(
    server, create_chat, provider, model_name, path
):
    """They may reject stream_options; every provider here has a custom base_url."""
    chat = create_chat(provider, model_name, path)

    assert _text_chunks(chat.stream("Count")) == PIECES
    assert "stream_options" not in server.requests[-1]


@pytest.mark.parametrize(
    "base_url",
    [
        "https://proxy.example.com/v1",
        "https://notapi.x.ai/v1",
        "https://api.x.ai.example.com/v1",
        "https://api.x.ai:8443/v1",
    ],
)
async def test_base_url_from_environment_on_another_host_turns_usage_off(
    monkeypatch, base_url
):
    monkeypatch.setenv("XAI_BASE_URL", base_url)
    model = AIFactory.create_language("xai", "grok-4.5", config={"api_key": "test-key"})
    chat = model.to_langchain()
    try:
        assert not chat.stream_usage
    finally:
        chat.http_client.close()
        await chat.http_async_client.aclose()


@pytest.mark.parametrize("supports_stream_usage", [False, True])
async def test_user_registered_profile_stream_usage_defaults_off_and_supports_opt_in(
    server, create_chat, monkeypatch, supports_stream_usage
):
    from esperanto.providers.llm import profiles as profiles_mod

    name = "custom-stream-usage-test"
    profile = profiles_mod.OpenAICompatibleProfile(
        name=name,
        base_url=f"http://127.0.0.1:{server.server_port}/v1",
        api_key_env="CUSTOM_STREAM_USAGE_TEST_KEY",
        supports_stream_usage=supports_stream_usage,
    )
    monkeypatch.setitem(profiles_mod._USER_PROFILES, name, profile)

    chat = create_chat(name, "test-model", "/v1")
    merged_sync = _merge(list(chat.stream("Count")))
    merged_async = _merge([chunk async for chunk in chat.astream("Count")])

    if supports_stream_usage:
        assert _tokens(merged_sync) == (5, 3)
        assert _tokens(merged_async) == (5, 3)
        for body in server.requests:
            assert body["stream_options"] == {"include_usage": True}
    else:
        assert _tokens(merged_sync) is None
        assert _tokens(merged_async) is None
        for body in server.requests:
            assert "stream_options" not in body


# --- Real-client streaming propagation for Anthropic, Mistral, Google, Vertex (#555) ---


def _anthropic_reply(body):
    if not body.get("stream"):
        payload = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": [{"type": "text", "text": ANSWER}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 3},
        }
        return "application/json", json.dumps(payload).encode()

    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-3-5-sonnet-20241022",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 5, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        *[
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": piece},
                },
            )
            for piece in PIECES
        ],
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 3},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    data = "".join(f"event: {name}\ndata: {json.dumps(ev)}\n\n" for name, ev in events)
    return "text/event-stream", data.encode()


def _gemini_reply(path):
    base = {
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 3,
            "totalTokenCount": 8,
        }
    }
    if "streamGenerateContent" not in path:
        payload = {
            "candidates": [
                {
                    "content": {"parts": [{"text": ANSWER}], "role": "model"},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            **base,
        }
        return "application/json", json.dumps(payload).encode()

    chunks = [
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": piece}], "role": "model"},
                    "finishReason": "STOP" if i == len(PIECES) - 1 else None,
                    "index": 0,
                }
            ],
            **(base if i == len(PIECES) - 1 else {}),
        }
        for i, piece in enumerate(PIECES)
    ]
    data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return "text/event-stream", data.encode()


class _MultiProviderHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else {}
        self.server.calls.append((self.path, body))
        if self.path.startswith("/v1/messages"):
            content_type, data = _anthropic_reply(body)
        elif "GenerateContent" in self.path or "generateContent" in self.path:
            content_type, data = _gemini_reply(self.path)
        else:
            content_type, data = _reply(body)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def multi_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MultiProviderHandler)
    httpd.calls = []
    thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _build_real_adapter(provider, port, **config):
    url = f"http://127.0.0.1:{port}"
    if provider == "anthropic":
        return AIFactory.create_language(
            "anthropic",
            "claude-3-5-sonnet-20241022",
            config={"api_key": "test-key", "base_url": f"{url}/v1", **config},
        )
    if provider == "mistral":
        return AIFactory.create_language(
            "mistral",
            "mistral-small-latest",
            config={"api_key": "test-key", "base_url": url, **config},
        )
    if provider == "google":
        return AIFactory.create_language(
            "google",
            "gemini-2.0-flash",
            config={"api_key": "test-key", "base_url": url, **config},
        )
    if provider == "vertex":
        from datetime import datetime, timedelta, timezone

        from google.oauth2.credentials import Credentials

        model = AIFactory.create_language(
            "vertex",
            "gemini-2.0-flash",
            config={
                "vertex_project": "test-proj",
                "vertex_location": "us-central1",
                "base_url": url,
                **config,
            },
        )
        model._credentials = Credentials(
            token="test-token",
            expiry=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1),
        )
        return model
    raise AssertionError(provider)


def _is_streaming_call(provider, path, body):
    if provider in ("google", "vertex"):
        return "streamGenerateContent" in path
    return body.get("stream") is True


NON_OPENAI_ADAPTERS = [
    pytest.param("anthropic", id="anthropic"),
    pytest.param("mistral", id="mistral"),
    pytest.param("google", id="google"),
    pytest.param("vertex", id="vertex"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", NON_OPENAI_ADAPTERS)
async def test_non_openai_streaming_true_reaches_langchain(
    multi_server, monkeypatch, provider
):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    chat = _build_real_adapter(provider, multi_server.server_port, streaming=True).to_langchain()

    assert chat.streaming is True
    assert chat.invoke("Count").content == ANSWER
    assert (await chat.ainvoke("Count")).content == ANSWER
    assert [
        _is_streaming_call(provider, path, body) for path, body in multi_server.calls
    ] == [True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", NON_OPENAI_ADAPTERS)
@pytest.mark.parametrize("config", NOT_STREAMING)
async def test_non_openai_invoke_does_not_stream_by_default(
    multi_server, monkeypatch, provider, config
):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    chat = _build_real_adapter(provider, multi_server.server_port, **config).to_langchain()

    assert chat.invoke("Count").content == ANSWER
    assert (await chat.ainvoke("Count")).content == ANSWER
    assert [
        _is_streaming_call(provider, path, body) for path, body in multi_server.calls
    ] == [False, False]
