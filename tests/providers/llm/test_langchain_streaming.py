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
    "base_url", [None, "https://api.openai.com/v1/", "https://eu.api.openai.com/v1"]
)
async def test_openai_stream_includes_usage(monkeypatch, base_url):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    requests = []

    def answer(request):
        body = json.loads(request.content)
        requests.append((request.url.host, body))
        content_type, data = _reply(body)
        return httpx.Response(200, headers={"Content-Type": content_type}, content=data)

    transport = httpx.MockTransport(answer)
    model = AIFactory.create_language(
        "openai", "gpt-4o", config={"api_key": "test-key", "base_url": base_url}
    )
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
        assert host.endswith("api.openai.com")
        assert body["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    "provider,model_name,path",
    [p for p in PROVIDERS if p.values[0] != "azure"],
)
def test_other_endpoints_are_not_asked_for_usage(
    server, create_chat, provider, model_name, path
):
    """They may reject stream_options; ``openai`` here has a custom base_url."""
    chat = create_chat(provider, model_name, path)

    assert _text_chunks(chat.stream("Count")) == PIECES
    assert "stream_options" not in server.requests[-1]
