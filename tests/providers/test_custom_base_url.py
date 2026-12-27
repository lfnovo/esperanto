"""A custom ``base_url`` reaches the wire for every HTTP provider (issue #374).

Each case builds a provider with a custom ``base_url`` (through factory config
and through the constructor argument), captures the first request with
``httpx.MockTransport`` and aborts it, then asserts the request host and path
prefix. Aborting the request keeps the test independent of each provider's
response format.
"""

from __future__ import annotations

import io
import os
from typing import Any, List

import httpx
import pytest

from esperanto import AIFactory
from esperanto.providers.vertex_auth import VertexAuthMixin

CUSTOM_BASE_URL = "https://custom.example.test/v1"

FACTORY_METHODS = {
    "language": "create_language",
    "embedding": "create_embedding",
    "reranker": "create_reranker",
    "speech_to_text": "create_speech_to_text",
    "text_to_speech": "create_text_to_speech",
}

CASES = [
    (service, provider)
    for service, providers in AIFactory._provider_modules.items()
    for provider in sorted(providers)
    if provider != "transformers"
]

ENV = {
    "OPENAI_API_KEY": "test",
    "ANTHROPIC_API_KEY": "test",
    "GOOGLE_API_KEY": "test",
    "GROQ_API_KEY": "test",
    "MISTRAL_API_KEY": "test",
    "OPENROUTER_API_KEY": "test",
    "PERPLEXITY_API_KEY": "test",
    "COHERE_API_KEY": "test",
    "CO_API_KEY": "test",
    "JINA_API_KEY": "test",
    "VOYAGE_API_KEY": "test",
    "ELEVENLABS_API_KEY": "test",
    "DEEPGRAM_API_KEY": "test",
    "XAI_API_KEY": "test",
    "MINIMAX_API_KEY": "test",
    "OPENAI_COMPATIBLE_API_KEY": "test",
    "AZURE_OPENAI_API_KEY": "test",
    "AZURE_OPENAI_API_VERSION": "2024-10-21",
    "VERTEX_PROJECT": "my-project",
    "VERTEX_LOCATION": "europe-west4",
}

SCRUBBED_ENV = [
    "OPENAI_BASE_URL",
    "GEMINI_API_BASE_URL",
    "OLLAMA_BASE_URL",
    "OLLAMA_API_BASE",
    "OPENROUTER_BASE_URL",
    "PERPLEXITY_BASE_URL",
    "XAI_BASE_URL",
    "OPENAI_COMPATIBLE_BASE_URL",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_APPLICATION_CREDENTIALS",
]


class _Captured(Exception):
    """Raised by the transport once the request has been recorded."""


@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SCRUBBED_ENV:
        monkeypatch.delenv(name, raising=False)
    for name in list(os.environ):
        if name.startswith(("AZURE_OPENAI_", "OPENAI_COMPATIBLE_")):
            monkeypatch.delenv(name, raising=False)
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(VertexAuthMixin, "_get_access_token", lambda self: "token")

    async def _token(self: Any) -> str:
        return "token"

    monkeypatch.setattr(VertexAuthMixin, "_aget_access_token", _token)


def _build(service: str, provider: str, via: str) -> Any:
    cls = AIFactory._import_provider_class(service, provider)
    # Azure needs a deployment name; the other providers have a default model.
    kwargs = {"model_name": "deployment"} if provider == "azure" else {}
    model = cls(base_url=CUSTOM_BASE_URL, **kwargs)
    if via == "argument":
        return model
    model_name = model.model_name or model._get_default_model()
    return getattr(AIFactory, FACTORY_METHODS[service])(
        provider, model_name, config={"base_url": CUSTOM_BASE_URL}
    )


def _audio() -> io.BytesIO:
    audio = io.BytesIO(b"\x00" * 16)
    audio.name = "sample.mp3"
    return audio


async def _call(model: Any, service: str, asynchronous: bool) -> None:
    if service == "language":
        messages = [{"role": "user", "content": "hi"}]
        if asynchronous:
            await model.achat_complete(messages)
        else:
            model.chat_complete(messages)
    elif service == "embedding":
        if asynchronous:
            await model.aembed(["hi"])
        else:
            model.embed(["hi"])
    elif service == "reranker":
        if asynchronous:
            await model.arerank("q", ["doc"])
        else:
            model.rerank("q", ["doc"])
    elif service == "speech_to_text":
        if asynchronous:
            await model.atranscribe(_audio())
        else:
            model.transcribe(_audio())
    else:
        voice = model.available_voices and next(iter(model.available_voices), "")
        if asynchronous:
            await model.agenerate_speech(text="hi", voice=voice or "alloy")
        else:
            model.generate_speech(text="hi", voice=voice or "alloy")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("via", ["config", "argument"])
@pytest.mark.parametrize(
    "service,provider", CASES, ids=[f"{s}-{p}" for s, p in CASES]
)
async def test_custom_base_url_reaches_the_wire(
    service: str, provider: str, via: str, asynchronous: bool, provider_env: None
) -> None:
    requests: List[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise _Captured

    model = _build(service, provider, via)
    transport = httpx.MockTransport(handle)
    with httpx.Client(transport=transport) as client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            model.client, model.async_client = client, async_client
            with pytest.raises(Exception):
                await _call(model, service, asynchronous)

    assert requests, f"{service}/{provider} sent no request"
    url = str(requests[0].url)
    assert url.startswith(CUSTOM_BASE_URL + "/"), url
    if provider == "vertex" and service != "text_to_speech":
        assert "/projects/my-project/locations/europe-west4/" in url


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("via", ["config", "argument"])
async def test_jina_embedding_accepts_the_deprecated_full_endpoint(
    via: str, asynchronous: bool, provider_env: None, wire: List[str]
) -> None:
    endpoint = CUSTOM_BASE_URL + "/embeddings"
    with pytest.warns(DeprecationWarning, match="/embeddings suffix") as caught:
        if via == "config":
            model = AIFactory.create_embedding(
                "jina", "jina-embeddings-v3", config={"base_url": endpoint}
            )
        else:
            cls = AIFactory._import_provider_class("embedding", "jina")
            model = cls(base_url=endpoint + "/")
    assert [w.filename for w in caught] == [__file__]
    assert model.base_url == CUSTOM_BASE_URL

    with pytest.raises(Exception):
        await _call(model, "embedding", asynchronous)
    assert wire == [endpoint]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_azure_stt_api_key_argument_reaches_the_wire(
    asynchronous: bool, provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AZURE_OPENAI_API_KEY")
    requests: List[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise _Captured

    cls = AIFactory._import_provider_class("speech_to_text", "azure")
    model = cls(
        model_name="deployment", api_key="argument-key", base_url=CUSTOM_BASE_URL
    )
    transport = httpx.MockTransport(handle)
    with httpx.Client(transport=transport) as client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            model.client, model.async_client = client, async_client
            with pytest.raises(Exception):
                await _call(model, "speech_to_text", asynchronous)
    assert requests[0].headers["api-key"] == "argument-key"


GOOGLE_SERVICES = ["embedding", "language", "speech_to_text", "text_to_speech"]


@pytest.mark.parametrize("service", GOOGLE_SERVICES)
def test_google_env_host_gets_version_and_base_url_wins(
    service: str, provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_BASE_URL", "https://gateway.example.test/")
    cls = AIFactory._import_provider_class(service, "google")

    assert cls().base_url == "https://gateway.example.test/v1beta"
    assert cls(base_url=CUSTOM_BASE_URL + "/").base_url == CUSTOM_BASE_URL


def test_google_default_base_url(provider_env: None) -> None:
    for service in GOOGLE_SERVICES:
        cls = AIFactory._import_provider_class(service, "google")
        assert (
            cls().base_url == "https://generativelanguage.googleapis.com/v1beta"
        )


@pytest.mark.parametrize("service", ["language", "embedding"])
def test_vertex_default_base_url_uses_location(
    service: str, provider_env: None
) -> None:
    cls = AIFactory._import_provider_class(service, "vertex")
    assert cls().base_url == "https://europe-west4-aiplatform.googleapis.com/v1"


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Record the URL of every request that reaches an httpx transport."""
    urls: List[str] = []

    def handle(self: Any, request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        raise _Captured

    async def ahandle(self: Any, request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        raise _Captured

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", ahandle)
    return urls


async def _invoke(model: Any, asynchronous: bool) -> None:
    with pytest.raises(Exception):
        if asynchronous:
            await model.ainvoke("hi")
        else:
            model.invoke("hi")


GROQ_LANGCHAIN_URLS = [
    # (base_url, URL chat_complete() and the LangChain model both request)
    (
        "https://proxy.example.test/openai/v1",
        "https://proxy.example.test/openai/v1/chat/completions",
    ),
    ("https://proxy.example.test/v1", "https://proxy.example.test/v1/chat/completions"),
    ("https://proxy.example.test", "https://proxy.example.test/chat/completions"),
    # An encoded slash stays encoded, with and without the suffix the SDK adds.
    (
        "https://proxy.example.test/a%2Fb/v1",
        "https://proxy.example.test/a%2Fb/v1/chat/completions",
    ),
    (
        "https://proxy.example.test/a%2Fb/openai/v1",
        "https://proxy.example.test/a%2Fb/openai/v1/chat/completions",
    ),
]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("base_url,expected", GROQ_LANGCHAIN_URLS)
async def test_groq_to_langchain_requests_the_native_url(
    base_url: str,
    expected: str,
    asynchronous: bool,
    provider_env: None,
    wire: List[str],
) -> None:
    pytest.importorskip("langchain_groq")
    from esperanto.providers.llm.groq import GroqLanguageModel

    model = GroqLanguageModel(base_url=base_url)
    await _invoke(model.to_langchain(), asynchronous)
    assert set(wire) == {expected}

    # The native call hits the same URL.
    with pytest.raises(Exception):
        if asynchronous:
            await model.achat_complete([{"role": "user", "content": "hi"}])
        else:
            model.chat_complete([{"role": "user", "content": "hi"}])
    assert wire[-1] == expected


async def test_groq_to_langchain_drops_stale_rewrite(
    provider_env: None, wire: List[str]
) -> None:
    pytest.importorskip("langchain_groq")
    from esperanto.providers.llm.groq import GroqLanguageModel

    model = GroqLanguageModel(base_url="https://proxy.example.test/v1")
    model.to_langchain()
    model.base_url = "https://proxy.example.test/openai/v1"
    await _invoke(model.to_langchain(), asynchronous=False)
    # The SDK retries, so every attempt must hit the same URL.
    assert set(wire) == {"https://proxy.example.test/openai/v1/chat/completions"}


@pytest.mark.parametrize(
    "first,second",
    [
        ("https://proxy.example.test", "https://proxy.example.test/openai/v1"),
        ("https://proxy.example.test/v1", "https://proxy.example.test/v2"),
        ("https://proxy.example.test/v1", "https://api.groq.com/openai/v1"),
    ],
)
async def test_groq_to_langchain_adapters_keep_their_endpoint(
    first: str, second: str, provider_env: None, wire: List[str]
) -> None:
    pytest.importorskip("langchain_groq")
    from esperanto.providers.llm.groq import GroqLanguageModel

    def expected(base_url: str) -> str:
        return f"{base_url}/chat/completions"

    model = GroqLanguageModel(base_url=first)
    earlier = model.to_langchain()
    model.base_url = second
    later = model.to_langchain()

    await _invoke(later, asynchronous=False)
    assert set(wire) == {expected(second)}
    wire.clear()
    # Converting again must not change where the earlier adapter goes.
    await _invoke(earlier, asynchronous=False)
    await _invoke(earlier, asynchronous=True)
    assert set(wire) == {expected(first)}


def test_groq_to_langchain_rewrite_clients_belong_to_the_adapter(
    provider_env: None,
) -> None:
    """The model keeps no reference to rewrite clients, so they cannot pile up."""
    pytest.importorskip("langchain_groq")
    import gc
    import weakref

    from esperanto.providers.llm.groq import GroqLanguageModel

    model = GroqLanguageModel(base_url="https://proxy.example.test/v1")
    refs = []
    for index in range(3):
        model.base_url = f"https://proxy.example.test/v{index}"
        adapter = model.to_langchain()
        refs.append(weakref.ref(adapter.client._client._client))
        del adapter
    gc.collect()
    # Every rewrite client is released once its adapter is gone.
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_groq_to_langchain_ignores_groq_api_base(
    asynchronous: bool,
    provider_env: None,
    wire: List[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langchain_groq")
    from esperanto.providers.llm.groq import GroqLanguageModel

    monkeypatch.setenv("GROQ_API_BASE", "https://ambient.example.test")
    model = GroqLanguageModel()
    with pytest.raises(Exception):
        await _call(model, "language", asynchronous)
    native = wire.pop()
    assert native == "https://api.groq.com/openai/v1/chat/completions"

    await _invoke(model.to_langchain(), asynchronous)
    assert set(wire) == {native}


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "base_url",
    [
        CUSTOM_BASE_URL,
        "https://custom.example.test/v1beta",
        "https://custom.example.test/gateway",
        "https://custom.example.test",
    ],
)
async def test_google_to_langchain_requests_the_native_url(
    base_url: str, asynchronous: bool, provider_env: None, wire: List[str]
) -> None:
    pytest.importorskip("langchain_google_genai")
    from esperanto.providers.llm.google import GoogleLanguageModel

    model = GoogleLanguageModel(base_url=base_url)
    expected = f"{base_url}/models/{model.get_model_name()}:"
    await _invoke(model.to_langchain(), asynchronous)
    # Same prefix chat_complete() uses, with no SDK version (v1beta) added.
    assert wire[0].startswith(expected), wire[0]

    with pytest.raises(Exception):
        if asynchronous:
            await model.achat_complete([{"role": "user", "content": "hi"}])
        else:
            model.chat_complete([{"role": "user", "content": "hi"}])
    assert wire[-1].startswith(expected), wire[-1]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_google_to_langchain_default_requests_the_native_url(
    asynchronous: bool,
    provider_env: None,
    wire: List[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langchain_google_genai")
    from esperanto.providers.llm.google import GoogleLanguageModel

    # google-genai reads this variable; the native calls do not.
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://ambient.example.test")
    model = GoogleLanguageModel()
    with pytest.raises(Exception):
        await _call(model, "language", asynchronous)
    native = wire.pop().split("?")[0]
    assert native.startswith("https://generativelanguage.googleapis.com/v1beta/")

    await _invoke(model.to_langchain(), asynchronous)
    assert {url.split("?")[0] for url in wire} == {native}


VERTEX_MODEL_PATH = (
    "/projects/my-project/locations/europe-west4/publishers/google/models/"
)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "base_url",
    [CUSTOM_BASE_URL, "https://custom.example.test/gateway", "https://custom.example.test"],
)
async def test_vertex_to_langchain_requests_the_native_url(
    base_url: str, asynchronous: bool, provider_env: None, wire: List[str]
) -> None:
    pytest.importorskip("langchain_google_genai")
    from google.oauth2.credentials import Credentials

    from esperanto.providers.llm.vertex import VertexLanguageModel

    model = VertexLanguageModel(base_url=base_url)
    model._credentials = Credentials(token="token")
    await _invoke(model.to_langchain(), asynchronous)
    # Same prefix chat_complete() uses, with no SDK version (v1beta1) added.
    assert wire[0].startswith(base_url + VERTEX_MODEL_PATH), wire[0]


VERTEX_ENDPOINTS = [
    ("us-central1", "https://us-central1-aiplatform.googleapis.com/v1"),
    ("global", "https://aiplatform.googleapis.com/v1"),
    ("us", "https://aiplatform.us.rep.googleapis.com/v1"),
    ("eu", "https://aiplatform.eu.rep.googleapis.com/v1"),
]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("via", ["argument", "config", "environment"])
@pytest.mark.parametrize("service", ["language", "embedding"])
@pytest.mark.parametrize("location,base_url", VERTEX_ENDPOINTS)
async def test_vertex_location_selects_the_endpoint(
    location: str,
    base_url: str,
    service: str,
    via: str,
    asynchronous: bool,
    provider_env: None,
    wire: List[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = AIFactory._import_provider_class(service, "vertex")
    if via == "argument":
        model = cls(vertex_location=location)
    elif via == "config":
        # The environment says europe-west4; config is more specific.
        model = getattr(AIFactory, FACTORY_METHODS[service])(
            "vertex", cls()._get_default_model(), config={"vertex_location": location}
        )
    else:
        monkeypatch.setenv("VERTEX_LOCATION", location)
        model = cls()
    with pytest.raises(Exception):
        await _call(model, service, asynchronous)
    expected = f"{base_url}/projects/my-project/locations/{location}/"
    assert wire[0].startswith(expected), wire[0]


@pytest.mark.parametrize("service", ["language", "embedding"])
def test_vertex_project_in_config_needs_no_environment(
    service: str, provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VERTEX_PROJECT")
    cls = AIFactory._import_provider_class(service, "vertex")
    model = cls(config={"vertex_project": "config-project"})
    assert "projects/config-project/" in model._get_model_path()
    with pytest.raises(ValueError, match="project ID not found"):
        cls(config={"vertex_project": ""})


def test_vertex_embedding_argument_wins_over_config(provider_env: None) -> None:
    cls = AIFactory._import_provider_class("embedding", "vertex")
    model = cls(
        vertex_project="argument",
        vertex_location="us",
        config={"vertex_project": "config", "vertex_location": "eu"},
    )
    assert model._get_model_path().startswith("projects/argument/locations/us/")
    assert model.base_url == "https://aiplatform.us.rep.googleapis.com/v1"


VERTEX_DEFAULTS = [
    ("language", "global", "https://aiplatform.googleapis.com/v1"),
    ("embedding", "us-central1", "https://us-central1-aiplatform.googleapis.com/v1"),
]


@pytest.mark.parametrize("service,location,base_url", VERTEX_DEFAULTS, ids=["language", "embedding"])
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_vertex_default_location(
    value: Any,
    service: str,
    location: str,
    base_url: str,
    asynchronous: bool,
    provider_env: None,
    wire: List[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VERTEX_LOCATION")
    if value is not None:
        monkeypatch.setenv("VERTEX_LOCATION", value)
    model = AIFactory._import_provider_class(service, "vertex")()
    with pytest.raises(Exception):
        await _call(model, service, asynchronous)
    model_path = f"projects/my-project/locations/{location}/publishers/google/models/{model._get_default_model()}"
    assert wire[0].startswith(f"{base_url}/{model_path}:"), wire[0]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_vertex_defaults_are_the_same_in_stream_and_langchain(
    asynchronous: bool,
    provider_env: None,
    wire: List[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langchain_google_genai")
    from google.oauth2.credentials import Credentials

    from esperanto.providers.llm.vertex import VertexLanguageModel

    monkeypatch.delenv("VERTEX_LOCATION")
    model = VertexLanguageModel()
    model._credentials = Credentials(token="token")
    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(Exception):
        if asynchronous:
            await model.achat_complete(messages, stream=True)
        else:
            model.chat_complete(messages, stream=True)
    await _invoke(model.to_langchain(), asynchronous)
    prefix = (
        "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/"
        "publishers/google/models/gemini-3.8-flash:"
    )
    assert len(wire) >= 2
    assert all(url.startswith(prefix) for url in wire), wire


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("location,base_url", VERTEX_ENDPOINTS)
async def test_vertex_to_langchain_default_requests_the_native_url(
    location: str,
    base_url: str,
    asynchronous: bool,
    provider_env: None,
    wire: List[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langchain_google_genai")
    from google.oauth2.credentials import Credentials

    from esperanto.providers.llm.vertex import VertexLanguageModel

    # google-genai reads this variable; the native calls do not.
    monkeypatch.setenv("GOOGLE_VERTEX_BASE_URL", "https://ambient.example.test")
    model = VertexLanguageModel(vertex_location=location)
    model._credentials = Credentials(token="token")
    with pytest.raises(Exception):
        await _call(model, "language", asynchronous)
    native = wire.pop()
    assert native.startswith(base_url + "/projects/my-project/"), native

    await _invoke(model.to_langchain(), asynchronous)
    assert {url.split("?")[0] for url in wire} == {native}
