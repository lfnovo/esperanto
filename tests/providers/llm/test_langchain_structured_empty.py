"""to_langchain() raises EmptyCompletionError on empty structured answers (#575)."""

import json
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from esperanto import AIFactory
from esperanto.common_types import EmptyCompletionError


class _ScriptedHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else {}
        self.server.requests.append((self.path, body))
        status, content_type, data = self.server.responder(self.path, body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def scripted_server(monkeypatch):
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
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ScriptedHandler)
    httpd.requests = []
    httpd.responder = lambda _path, _body: (200, "application/json", b"{}")
    thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _json_response(payload):
    return 200, "application/json", json.dumps(payload).encode()


def _openai_payload(content, finish_reason, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return _json_response(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
        }
    )


def _anthropic_payload(blocks, stop_reason):
    return _json_response(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 2},
        }
    )


def _gemini_payload(parts, finish_reason):
    return _json_response(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": parts},
                    "finishReason": finish_reason,
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 0,
                "totalTokenCount": 5,
            },
        }
    )


def _ollama_payload(content, done_reason):
    return _json_response(
        {
            "model": "llama3",
            "created_at": "2027-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": done_reason,
            "prompt_eval_count": 5,
            "eval_count": 0,
        }
    )


def _build_openai_compat_chat(server, provider, model_name, path, *, structured):
    url = f"http://127.0.0.1:{server.server_port}{path}"
    config = {"api_key": "test-key"}
    if structured is not None:
        config["structured"] = structured
    if provider == "azure":
        config["azure_endpoint"] = url
        if not path:
            config["api_version"] = "2024-10-21"
    else:
        config["base_url"] = url
    return AIFactory.create_language(provider, model_name, config=config).to_langchain()


def _build_vertex_chat(server, *, structured):
    from google.oauth2.credentials import Credentials

    model = AIFactory.create_language(
        "vertex",
        "gemini-2.0-flash",
        config={
            "vertex_project": "test-proj",
            "vertex_location": "us-central1",
            "base_url": f"http://127.0.0.1:{server.server_port}",
            "structured": structured,
        },
    )
    model._credentials = Credentials(
        token="test-token",
        expiry=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1),
    )
    return model.to_langchain()


OPENAI_PROVIDERS = [
    pytest.param("openai", "gpt-4o", "/v1", id="openai"),
    pytest.param("azure", "my-deployment", "", id="azure-classic"),
    pytest.param("azure", "my-deployment", "/openai/v1", id="azure-v1"),
    pytest.param("openrouter", "openai/gpt-4o", "/v1", id="openrouter"),
    pytest.param("openai-compatible", "some-model", "/v1", id="openai-compatible"),
]

JSON_MODE = {"type": "json_object"}


@pytest.mark.parametrize("provider,model_name,path", OPENAI_PROVIDERS)
@pytest.mark.parametrize(
    ("finish_reason", "expected_cause"),
    [
        ("length", openai.LengthFinishReasonError),
        ("content_filter", openai.ContentFilterFinishReasonError),
        ("stop", None),
    ],
)
def test_openai_compatible_empty_structured_sync(
    scripted_server, provider, model_name, path, finish_reason, expected_cause
):
    scripted_server.responder = lambda _p, _b: _openai_payload("", finish_reason)
    chat = _build_openai_compat_chat(
        scripted_server, provider, model_name, path, structured=JSON_MODE
    )
    expected_cls = AzureChatOpenAI if provider == "azure" and not path else ChatOpenAI
    assert isinstance(chat, expected_cls)
    try:
        with pytest.raises(EmptyCompletionError) as exc_info:
            chat.invoke("hi")
        assert exc_info.value.finish_reason == finish_reason
        if expected_cause is not None:
            assert isinstance(exc_info.value.__cause__, expected_cause)
    finally:
        chat.http_client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,model_name,path", OPENAI_PROVIDERS)
@pytest.mark.parametrize(
    ("finish_reason", "expected_cause"),
    [
        ("length", openai.LengthFinishReasonError),
        ("content_filter", openai.ContentFilterFinishReasonError),
        ("stop", None),
    ],
)
async def test_openai_compatible_empty_structured_async(
    scripted_server, provider, model_name, path, finish_reason, expected_cause
):
    scripted_server.responder = lambda _p, _b: _openai_payload("", finish_reason)
    chat = _build_openai_compat_chat(
        scripted_server, provider, model_name, path, structured=JSON_MODE
    )
    try:
        with pytest.raises(EmptyCompletionError) as exc_info:
            await chat.ainvoke("hi")
        assert exc_info.value.finish_reason == finish_reason
        if expected_cause is not None:
            assert isinstance(exc_info.value.__cause__, expected_cause)
    finally:
        chat.http_client.close()
        await chat.http_async_client.aclose()


def test_openai_structured_returns_text_and_ignores_tool_calls_and_unstructured(
    scripted_server,
):
    scripted_server.responder = lambda _p, _b: _openai_payload('{"ok": true}', "stop")
    chat = _build_openai_compat_chat(
        scripted_server, "openai", "gpt-4o", "/v1", structured=JSON_MODE
    )
    try:
        assert chat.invoke("hi").content == '{"ok": true}'

        scripted_server.responder = lambda _p, _b: _openai_payload(
            "",
            "tool_calls",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "ping", "arguments": "{}"},
                }
            ],
        )
        msg = chat.invoke("hi")
        assert msg.tool_calls
    finally:
        chat.http_client.close()

    scripted_server.responder = lambda _p, _b: _openai_payload("", "length")
    plain = _build_openai_compat_chat(
        scripted_server, "openai", "gpt-4o", "/v1", structured=None
    )
    try:
        assert plain.invoke("hi").content == ""
    finally:
        plain.http_client.close()


@pytest.mark.parametrize(
    ("blocks", "stop_reason", "expected_reason"),
    [
        ([], "max_tokens", "length"),
        ([{"type": "thinking", "thinking": "hmm", "signature": "sig"}], "max_tokens", "length"),
        ([], "refusal", "content_filter"),
    ],
)
def test_anthropic_empty_structured_sync(
    scripted_server, blocks, stop_reason, expected_reason
):
    scripted_server.responder = lambda _p, _b: _anthropic_payload(blocks, stop_reason)
    chat = AIFactory.create_language(
        "anthropic",
        "claude-3-5-sonnet-20241022",
        config={
            "api_key": "test-key",
            "base_url": f"http://127.0.0.1:{scripted_server.server_port}",
            "structured": JSON_MODE,
        },
    ).to_langchain()
    assert isinstance(chat, ChatAnthropic)
    with pytest.raises(EmptyCompletionError) as exc_info:
        chat.invoke("hi")
    assert exc_info.value.finish_reason == expected_reason


@pytest.mark.asyncio
async def test_anthropic_structured_async_empty_and_text(scripted_server):
    scripted_server.responder = lambda _p, _b: _anthropic_payload([], "max_tokens")
    chat = AIFactory.create_language(
        "anthropic",
        "claude-3-5-sonnet-20241022",
        config={
            "api_key": "test-key",
            "base_url": f"http://127.0.0.1:{scripted_server.server_port}",
            "structured": JSON_MODE,
        },
    ).to_langchain()
    with pytest.raises(EmptyCompletionError) as exc_info:
        await chat.ainvoke("hi")
    assert exc_info.value.finish_reason == "length"

    scripted_server.responder = lambda _p, _b: _anthropic_payload(
        [{"type": "text", "text": '{"ok": true}'}], "end_turn"
    )
    assert (await chat.ainvoke("hi")).content == '{"ok": true}'


@pytest.mark.parametrize("provider", ["google", "vertex"])
@pytest.mark.parametrize(
    ("finish_reason", "expected_reason"),
    [
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
    ],
)
def test_gemini_empty_structured_sync(
    scripted_server, provider, finish_reason, expected_reason
):
    scripted_server.responder = lambda _p, _b: _gemini_payload([], finish_reason)
    if provider == "google":
        chat = AIFactory.create_language(
            "google",
            "gemini-2.0-flash",
            config={
                "api_key": "test-key",
                "base_url": f"http://127.0.0.1:{scripted_server.server_port}",
                "structured": JSON_MODE,
            },
        ).to_langchain()
    else:
        chat = _build_vertex_chat(scripted_server, structured=JSON_MODE)
    assert isinstance(chat, ChatGoogleGenerativeAI)
    with pytest.raises(EmptyCompletionError) as exc_info:
        chat.invoke("hi")
    assert exc_info.value.finish_reason == expected_reason


@pytest.mark.asyncio
async def test_google_structured_async_empty_and_text(scripted_server):
    scripted_server.responder = lambda _p, _b: _gemini_payload([], "MAX_TOKENS")
    chat = AIFactory.create_language(
        "google",
        "gemini-2.0-flash",
        config={
            "api_key": "test-key",
            "base_url": f"http://127.0.0.1:{scripted_server.server_port}",
            "structured": JSON_MODE,
        },
    ).to_langchain()
    with pytest.raises(EmptyCompletionError) as exc_info:
        await chat.ainvoke("hi")
    assert exc_info.value.finish_reason == "length"

    scripted_server.responder = lambda _p, _b: _gemini_payload(
        [{"text": '{"ok": true}'}], "STOP"
    )
    assert (await chat.ainvoke("hi")).content == '{"ok": true}'


@pytest.mark.parametrize("done_reason", ["length", "stop"])
def test_ollama_empty_structured_sync(scripted_server, done_reason):
    scripted_server.responder = lambda _p, _b: _ollama_payload("", done_reason)
    chat = AIFactory.create_language(
        "ollama",
        "llama3",
        config={
            "base_url": f"http://127.0.0.1:{scripted_server.server_port}",
            "structured": JSON_MODE,
        },
    ).to_langchain()
    assert isinstance(chat, ChatOllama)
    with pytest.raises(EmptyCompletionError) as exc_info:
        chat.invoke("hi")
    assert exc_info.value.finish_reason == done_reason


@pytest.mark.asyncio
async def test_ollama_structured_async_empty_and_text(scripted_server):
    scripted_server.responder = lambda _p, _b: _ollama_payload("", "length")
    chat = AIFactory.create_language(
        "ollama",
        "llama3",
        config={
            "base_url": f"http://127.0.0.1:{scripted_server.server_port}",
            "structured": JSON_MODE,
        },
    ).to_langchain()
    with pytest.raises(EmptyCompletionError) as exc_info:
        await chat.ainvoke("hi")
    assert exc_info.value.finish_reason == "length"

    scripted_server.responder = lambda _p, _b: _ollama_payload('{"ok": true}', "stop")
    assert (await chat.ainvoke("hi")).content == '{"ok": true}'
