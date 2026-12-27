"""API errors must keep the reason the provider gave, whatever the JSON shape."""

import asyncio

import httpx
import pytest

from esperanto import AIFactory
from esperanto.model_discovery import _model_cache, get_mistral_models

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
        ({"detail": "Invalid API Key"}, "^Mistral API error: HTTP 401: .*Invalid API Key"),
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
