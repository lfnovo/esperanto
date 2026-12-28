"""The converted model streams when the caller asks it to (#550).

LangChain reads an explicit ``streaming=False`` as "never stream", so passing
Esperanto's default made ``.stream()`` return the whole answer in one chunk.
These tests run the real LangChain clients against a local server.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from esperanto import AIFactory

PIECES = ['{"count"', ": ", "3}"]
ANSWER = "".join(PIECES)


class _ChatHandler(BaseHTTPRequestHandler):
    """Answers as SSE when the request has ``stream: true``, as JSON otherwise."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        common = {"id": "chatcmpl-1", "created": 1, "model": "test-model"}
        if body.get("stream"):
            deltas = [{"role": "assistant", "content": ""}]
            deltas += [{"content": piece} for piece in PIECES]
            choices = [{"index": 0, "delta": d, "finish_reason": None} for d in deltas]
            choices.append({"index": 0, "delta": {}, "finish_reason": "stop"})
            events = [
                json.dumps(
                    {**common, "object": "chat.completion.chunk", "choices": [choice]}
                )
                for choice in choices
            ]
            payload = "".join(f"data: {event}\n\n" for event in [*events, "[DONE]"])
            content_type = "text/event-stream"
        else:
            message = {"role": "assistant", "content": ANSWER}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            payload = json.dumps(
                {**common, "object": "chat.completion", "choices": [choice]}
            )
            content_type = "application/json"
        data = payload.encode()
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


@pytest.fixture
def create(server, monkeypatch):
    for name in (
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

    def _create(provider, model_name, path, **config):
        url = f"http://127.0.0.1:{server.server_port}{path}"
        config["api_key"] = "test-key"
        if provider == "azure":
            config["azure_endpoint"] = url
            if not path:
                config["api_version"] = "2024-10-21"
        else:
            config["base_url"] = url
        return AIFactory.create_language(provider, model_name, config=config)

    return _create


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
def test_stream_returns_every_chunk(server, create, provider, model_name, path, config):
    chat = create(provider, model_name, path, **config).to_langchain()

    assert _text_chunks(chat.stream("Count")) == PIECES
    assert server.requests[-1]["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("config", NOT_STREAMING)
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
async def test_astream_returns_every_chunk(
    server, create, provider, model_name, path, config
):
    chat = create(provider, model_name, path, **config).to_langchain()

    assert _text_chunks([chunk async for chunk in chat.astream("Count")]) == PIECES
    assert server.requests[-1]["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
async def test_invoke_does_not_stream_by_default(
    server, create, provider, model_name, path
):
    chat = create(provider, model_name, path).to_langchain()

    assert chat.invoke("Count").content == ANSWER
    assert (await chat.ainvoke("Count")).content == ANSWER
    assert [bool(body.get("stream")) for body in server.requests] == [False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
async def test_streaming_true_reaches_langchain(
    server, create, provider, model_name, path
):
    chat = create(provider, model_name, path, streaming=True).to_langchain()

    assert chat.streaming is True
    assert chat.invoke("Count").content == ANSWER
    assert (await chat.ainvoke("Count")).content == ANSWER
    assert [body.get("stream") for body in server.requests] == [True, True]


@pytest.mark.parametrize("provider,model_name,path", PROVIDERS)
def test_stream_with_json_output(server, create, provider, model_name, path):
    """LangChain streams through another SDK method when response_format is set."""
    model = create(provider, model_name, path, structured={"type": "json"})

    chunks = list(model.to_langchain().stream("Count"))

    assert _text_chunks(chunks) == PIECES
    assert server.requests[-1]["stream"] is True


@pytest.mark.parametrize("path", ["", "/openai/v1"])
def test_azure_streaming_override_still_disables_streaming(server, create, path):
    """An override of to_langchain() goes to LangChain as it is, False included."""
    chat = create("azure", "my-deployment", path).to_langchain(streaming=False)

    assert _text_chunks(chat.stream("Count")) == [ANSWER]
    assert not server.requests[-1].get("stream")
