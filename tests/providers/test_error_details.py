"""API errors must keep the reason the provider gave, whatever the JSON shape."""

import asyncio
import io

import httpx
import pytest

from esperanto import AIFactory
from esperanto.model_discovery import _model_cache, get_mistral_models
from esperanto.utils.connect import api_error, wrap_error

SECRET = "key-that-must-not-leak"

# Every registered class, so a new provider is covered without editing this file.
# Transformers runs locally and has no API.
PROVIDERS = [
    pytest.param(service_type, provider, id=f"{service_type}-{provider}")
    for service_type, providers in AIFactory._provider_modules.items()
    for provider in providers
    if provider != "transformers"
]


def _error(service_type: str, provider: str, response: httpx.Response) -> str:
    model_class = AIFactory._import_provider_class(service_type, provider)
    model = model_class.__new__(model_class)  # the handler needs no credentials
    handle = getattr(model, "_response_json", model._handle_error)  # MiniMax wraps it
    with pytest.raises(RuntimeError) as exc:
        handle(response)
    return str(exc.value)


@pytest.mark.parametrize("service_type, provider", PROVIDERS)
@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "Invalid model: foo"}},
        {"error": {"message": "Invalid model: foo", "code": None, "param": None}},
        {"error": "Invalid model: foo"},
        {"detail": "Invalid model: foo"},
        {"detail": {"message": "Invalid model: foo", "status": "invalid"}},
        {"object": "error", "message": "Invalid model: foo", "code": "1500"},
        {"err_code": "INVALID", "err_msg": "Invalid model: foo"},
        {"base_resp": {"status_code": 1, "status_msg": "Invalid model: foo"}},
        {"error": None, "message": "Invalid model: foo"},
    ],
    ids=[
        "error-object", "error-object-null-fields", "error-string", "detail",
        "detail-object", "message", "err-msg", "base-resp", "null-error",
    ],
)
def test_known_message_is_shown_alone(service_type, provider, body):
    message = _error(service_type, provider, httpx.Response(400, json=body))
    assert message.endswith("error: Invalid model: foo")


@pytest.mark.parametrize("service_type, provider", PROVIDERS)
@pytest.mark.parametrize(
    "body",
    [
        {"reason": "Invalid model: foo"},
        {"error": {"code": 1, "reason": "Invalid model: foo"}},
        {"error": {"message": None, "reason": "Invalid model: foo"}},
        {"error": {"message": "", "reason": "Invalid model: foo"}},
        {"error": {"message": {"text": "Invalid model: foo"}}},
        {"error": "invalid_request", "reason": "Invalid model: foo"},
        {"error": "Bad Request", "message": "Invalid model: foo"},
        {"message": "Bad Request", "detail": "Invalid model: foo"},
        {"message": 0, "detail": False, "reason": "Invalid model: foo"},
        {"detail": [{"loc": ["body", "model"], "msg": "Invalid model: foo"}]},
        [{"error": {"message": "Invalid model: foo"}}],
        "Invalid model: foo",
    ],
)
def test_other_json_shows_the_body(service_type, provider, body):
    message = _error(service_type, provider, httpx.Response(400, json=body))
    assert "error: HTTP 400: " in message
    assert "Invalid model: foo" in message


@pytest.mark.parametrize("service_type, provider", PROVIDERS)
@pytest.mark.parametrize(
    "content, expected",
    [
        (b"", "HTTP 502"),
        (b" \n", "HTTP 502"),
        (b"null", "HTTP 502: null"),
        (b'{"error": ', 'HTTP 502: {"error": '),
        (b"<h1>Bad gateway</h1>", "HTTP 502: <h1>Bad gateway</h1>"),
        (b"x" * 1000, "HTTP 502: " + "x" * 1000),
        (b"x" * 1001, "HTTP 502: " + "x" * 1000 + "... (1001 characters in total)"),
    ],
    ids=["empty", "blank", "null", "malformed", "html", "at-limit", "over-limit"],
)
def test_body_without_json_message(service_type, provider, content, expected):
    message = _error(service_type, provider, httpx.Response(502, content=content))
    assert message.endswith(f"error: {expected}")


@pytest.mark.parametrize("service_type, provider", PROVIDERS)
def test_each_provider_names_itself(service_type, provider):
    """An inherited prefix would blame another provider."""
    names = {
        "azure": "Azure OpenAI",
        "openai-compatible": "OpenAI-compatible",
        "vertex": "Cloud Text-to-Speech" if service_type == "text_to_speech" else "Vertex AI",
    }
    message = _error(service_type, provider, httpx.Response(500))
    assert message.lower().startswith(names.get(provider, provider).lower())


def _compatible_llm(handler):
    model = AIFactory.create_language(
        "openai-compatible", "foo", config={"api_key": SECRET, "base_url": "http://localhost/v1"}
    )
    model.client = httpx.Client(transport=httpx.MockTransport(handler))
    model.async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return model


def test_reason_reaches_the_caller_sync_and_async():
    """The case from issue #504: a top-level message was reported as ``HTTP 400``."""
    model = _compatible_llm(
        lambda request: httpx.Response(400, json={"object": "error", "message": "Model foo not found"})
    )
    messages = [{"role": "user", "content": "hi"}]

    with pytest.raises(RuntimeError) as sync_error:
        model.chat_complete(messages)
    with pytest.raises(RuntimeError) as async_error:
        asyncio.run(model.achat_complete(messages))

    assert str(sync_error.value) == "OpenAI-compatible endpoint error: Model foo not found"
    assert str(async_error.value) == str(sync_error.value)
    assert SECRET not in str(sync_error.value)


class _Unread(httpx.SyncByteStream, httpx.AsyncByteStream):
    """A body that, as over the network, is not loaded until someone reads it."""

    def __iter__(self):
        yield b'{"error": {"message": "Model foo not found"}}'

    async def __aiter__(self):
        for part in self:
            yield part


@pytest.mark.parametrize("provider", [
    p for p in AIFactory._provider_modules["language"] if p != "transformers"
])
def test_streaming_shows_the_reason_sync_and_async(provider, monkeypatch):
    if provider == "vertex":
        auth = "esperanto.providers.vertex_auth.VertexAuthMixin._read_or_refresh_token"
        monkeypatch.setattr(auth, lambda self: "token")
    config = {
        "api_key": SECRET,
        "base_url": "http://localhost/v1",
        "api_version": "2024-10-21",
        "vertex_project": "project",
    }
    model = AIFactory.create_language(provider, "foo", config=config)
    transport = httpx.MockTransport(lambda request: httpx.Response(400, stream=_Unread()))
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)
    messages = [{"role": "user", "content": "hi"}]

    async def consume():
        async for _ in await model.achat_complete(messages, stream=True):
            pass

    with pytest.raises(RuntimeError, match="error: Model foo not found$"):
        list(model.chat_complete(messages, stream=True))
    with pytest.raises(RuntimeError, match="error: Model foo not found$"):
        asyncio.run(consume())


def test_provider_without_a_prefix_uses_its_name():
    from esperanto.providers.llm.openai import OpenAILanguageModel

    class Custom(OpenAILanguageModel):
        _ERROR_PREFIX = None

        @property
        def provider(self):
            return "custom"

    model = Custom(api_key=SECRET)
    with pytest.raises(RuntimeError, match="^custom API error: HTTP 503$"):
        model._handle_error(httpx.Response(503))


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"message": "Invalid API Key"}, "^Mistral API error: Invalid API Key$"),
        ({"detail": "Invalid API Key"}, "^Mistral API error: Invalid API Key$"),
        ({"message": None, "code": "1500"}, "^Mistral API error: HTTP 401: .*1500"),
        ({"message": "", "code": "1500"}, "^Mistral API error: HTTP 401: .*1500"),
    ],
    ids=["message", "detail", "null", "empty"],
)
def test_mistral_model_listing_keeps_reason(monkeypatch, body, expected):
    monkeypatch.setattr(
        "esperanto.model_discovery.httpx.get",
        lambda *args, **kwargs: httpx.Response(401, json=body),
    )
    _model_cache.clear()
    with pytest.raises(RuntimeError, match=expected):
        get_mistral_models(api_key="test-key")


def _model(service_type, provider, handler, monkeypatch, **config):
    if provider == "vertex":
        auth = "esperanto.providers.vertex_auth.VertexAuthMixin._read_or_refresh_token"
        monkeypatch.setattr(auth, lambda self: "token")
    config = {
        "api_key": SECRET,
        "base_url": "http://localhost/v1",
        "api_version": "2024-10-21",
        "vertex_project": "project",
        **config,
    }
    model_class = AIFactory._import_provider_class(service_type, provider)
    model = model_class(model_name="foo", config=config)
    model.client = httpx.Client(transport=httpx.MockTransport(handler))
    model.async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return model


# The public call of each kind of model: sync name, async name, arguments.
CALLS = {
    "language": ("chat_complete", "achat_complete", lambda: ([{"role": "user", "content": "hi"}],)),
    "embedding": ("embed", "aembed", lambda: (["hi"],)),
    "reranker": ("rerank", "arerank", lambda: ("hi", ["a", "b"])),
    "speech_to_text": ("transcribe", "atranscribe", lambda: (io.BytesIO(b"audio"),)),
    "text_to_speech": ("generate_speech", "agenerate_speech", lambda: ("hi", "en-US-voice")),
}


def _call_errors(model, service_type, **kwargs):
    """The errors a caller catches from the sync and from the async call."""
    sync_name, async_name, args = CALLS[service_type]
    with pytest.raises(Exception) as sync_error:
        getattr(model, sync_name)(*args(), **kwargs)
    with pytest.raises(Exception) as async_error:
        asyncio.run(getattr(model, async_name)(*args(), **kwargs))
    return sync_error.value, async_error.value


@pytest.mark.parametrize("service_type, provider", PROVIDERS)
@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
def test_caller_gets_the_status_code(service_type, provider, status, monkeypatch):
    model = _model(
        service_type,
        provider,
        lambda request: httpx.Response(status, json={"error": {"message": "Refused"}}),
        monkeypatch,
    )
    for error in _call_errors(model, service_type):
        assert type(error) is RuntimeError
        assert error.status_code == status
        assert str(error).endswith("error: Refused")
        assert SECRET not in str(error)


@pytest.mark.parametrize("provider", [
    p for p in AIFactory._provider_modules["language"] if p != "transformers"
])
@pytest.mark.parametrize("status", [401, 429, 500])
def test_streaming_call_gets_the_status_code(provider, status, monkeypatch):
    model = _model(
        "language", provider, lambda request: httpx.Response(status, stream=_Unread()), monkeypatch
    )
    for error in _call_errors(model, "language", stream=True):
        assert type(error) is RuntimeError
        assert error.status_code == status


@pytest.mark.parametrize("service_type, provider", PROVIDERS)
@pytest.mark.parametrize("failure", [httpx.ReadTimeout, httpx.ConnectError])
def test_no_answer_has_no_status_code(service_type, provider, failure, monkeypatch):
    def fail(request):
        raise failure("no answer", request=request)

    model = _model(service_type, provider, fail, monkeypatch)
    for error in _call_errors(model, service_type):
        assert isinstance(error, (RuntimeError, httpx.RequestError))
        assert not hasattr(error, "status_code")


def test_failure_inside_a_200_has_no_status_code(monkeypatch):
    """MiniMax's own code and a stream event are not an HTTP status."""
    body = {"base_resp": {"status_code": 1004, "status_msg": "Refused"}}
    model = _model(
        "text_to_speech", "minimax", lambda request: httpx.Response(200, json=body), monkeypatch
    )
    for error in _call_errors(model, "text_to_speech"):
        assert str(error) == "MiniMax API error: Refused"
        assert not hasattr(error, "status_code")

    event = b'data: {"error": {"message": "Refused", "code": 429}}\n\n'
    model = _model(
        "language", "openrouter", lambda request: httpx.Response(200, content=event), monkeypatch
    )
    with pytest.raises(RuntimeError, match="error: Refused$") as exc:
        list(model.chat_complete([{"role": "user", "content": "hi"}], stream=True))
    assert not hasattr(exc.value, "status_code")


@pytest.mark.parametrize("provider", ["openrouter", "openai-compatible"])
def test_unsupported_schema_error_keeps_the_status_code(provider, monkeypatch):
    model = _model(
        "language",
        provider,
        lambda request: httpx.Response(
            400, json={"error": {"message": "json_schema is not supported"}}
        ),
        monkeypatch,
    )
    model.structured = {"type": "json_schema", "name": "s", "schema": {"type": "object"}}
    for error in _call_errors(model, "language"):
        assert type(error) is RuntimeError
        assert "schema-driven structured output" in str(error)
        assert error.status_code == 400


@pytest.mark.parametrize("status", [401, 429, 500])
def test_model_discovery_error_has_the_status_code(monkeypatch, status):
    monkeypatch.setattr(
        "esperanto.model_discovery.httpx.get", lambda *args, **kwargs: httpx.Response(status)
    )
    _model_cache.clear()
    with pytest.raises(RuntimeError) as exc:
        get_mistral_models(api_key="test-key")
    assert str(exc.value) == f"Mistral API error: HTTP {status}"
    assert exc.value.status_code == status


@pytest.mark.parametrize(
    "status, kept",
    [(None, False), (0, False), (200, False), (399, False), (400, True), (599, True), (600, False)],
)
def test_only_an_http_error_status_is_kept(status, kept):
    assert hasattr(api_error("Refused", status), "status_code") is kept


@pytest.mark.parametrize("status", [None, "429", False, {}])
def test_wrapping_ignores_a_status_code_that_is_not_a_status(status):
    cause = ValueError("Refused")
    cause.status_code = status
    assert not hasattr(wrap_error("Failed", cause), "status_code")
    assert not hasattr(wrap_error("Failed", ValueError("Refused")), "status_code")
