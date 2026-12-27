"""Reasoning models drop temperature and top_p: the caller is told, once per call.

Covers every class that drops them (OpenAI, OpenAI-compatible, OpenRouter and
Azure), on each path, through the real HTTP client with a mock transport.
"""

import json
import warnings

import httpx
import pytest
from langchain_core.messages import HumanMessage

from esperanto.providers.llm.azure import AzureLanguageModel
from esperanto.providers.llm.openai import OpenAILanguageModel
from esperanto.providers.llm.openai_compatible import OpenAICompatibleLanguageModel
from esperanto.providers.llm.openrouter import OpenRouterLanguageModel

from .fake_stream import openai_events

MESSAGES = [{"role": "user", "content": "Hi"}]
NATIVE = ["sync", "async", "sync-stream", "async-stream"]
# OpenRouter's to_langchain() hands sampling parameters to LangChain, tested at the end.
CASES = [
    (provider, path)
    for provider in ("openai", "openai-compatible", "openrouter", "azure", "azure-v1")
    for path in (*NATIVE, "langchain")
    if (provider, path) != ("openrouter", "langchain")
]
# to_langchain() takes overrides on Azure only, tested at the end.
SOURCES = [
    (provider, path, source)
    for provider, path in CASES
    for source in ("constructor", "config", "call")
    if (path, source) != ("langchain", "call")
]
REASONING_MODELS = ["o1", "o3-mini", "o4-mini", "gpt-5", "gpt-6-luna"]
COMPLETION = {
    "id": "x",
    "created": 0,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
}


def make_model(provider, name="gpt-5", handler=None, **kwargs):
    """Build a model whose requests are recorded in ``model.sent``."""
    if provider.startswith("azure"):
        cls = AzureLanguageModel
        kwargs["base_url"] = "https://offline.invalid"
        if provider == "azure-v1":
            kwargs["base_url"] += "/openai/v1"
        kwargs["config"] = {"api_version": "2024-10-21", **kwargs.get("config", {})}
    else:
        cls = {
            "openai": OpenAILanguageModel,
            "openai-compatible": OpenAICompatibleLanguageModel,
            "openrouter": OpenRouterLanguageModel,
        }[provider]
        kwargs["base_url"] = "https://offline.invalid/v1"
    model = cls(model_name=name, api_key="test-key", **kwargs)
    model.sent = []

    def respond(request):
        payload = json.loads(request.content)
        model.sent.append(payload)
        if handler:
            return handler(payload)
        if payload["stream"]:
            return httpx.Response(200, content=b"".join(openai_events(["ok"])))
        return httpx.Response(200, json=COMPLETION)

    transport = httpx.MockTransport(respond)
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)
    return model


async def request(model, path, **call):
    """Run one call on the given path and return the request it sends."""
    if path == "langchain":
        chat = model.to_langchain(**call)
        return chat._get_request_payload([HumanMessage(content="Hi")])
    if path.endswith("-stream"):
        call["stream"] = True
    if path.startswith("async"):
        result = await model.achat_complete(MESSAGES, **call)
        if path == "async-stream":
            async for _ in result:
                pass
    else:
        result = model.chat_complete(MESSAGES, **call)
        if path == "sync-stream":
            list(result)
    return model.sent[-1]


async def dropped_by(model, path, **call):
    """Return (request, messages of the sampling warnings, their file names)."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        payload = await request(model, path, **call)
    found = [w for w in record if "reasoning model" in str(w.message)]
    assert all(w.category is UserWarning for w in found)
    return payload, [str(w.message) for w in found], [w.filename for w in found]


def assert_sampling_not_sent(payload):
    assert "top_p" not in payload
    # LangChain gets the only value the older reasoning models take.
    assert payload.get("temperature", 1) == 1


@pytest.mark.parametrize("provider, path, source", SOURCES)
@pytest.mark.parametrize(
    "values, named",
    [
        ({"temperature": 0.2}, "dropping temperature=0.2 and using"),
        ({"temperature": 0}, "dropping temperature=0 and using"),
        ({"top_p": 0.5}, "dropping top_p=0.5 and using"),
        ({"top_p": 0.0}, "dropping top_p=0.0 and using"),
        (
            {"temperature": 0.2, "top_p": 0.5},
            "dropping temperature=0.2 and top_p=0.5 and using",
        ),
    ],
)
async def test_dropped_value_is_named(provider, path, source, values, named):
    instance = {
        "constructor": values,
        "config": {"config": values},
        "call": {},
    }[source]
    model = make_model(provider, **instance)

    payload, messages, files = await dropped_by(
        model, path, **(values if source == "call" else {})
    )

    assert_sampling_not_sent(payload)
    assert len(messages) == 1
    assert named in messages[0]
    assert "'gpt-5'" in messages[0]
    assert files == [__file__]


@pytest.mark.parametrize("name", REASONING_MODELS)
@pytest.mark.parametrize("provider, path", CASES)
async def test_every_reasoning_family_warns_only_for_chosen_values(provider, path, name):
    chosen, messages, _ = await dropped_by(
        make_model(provider, name, temperature=0.2), path
    )
    assert_sampling_not_sent(chosen)
    assert len(messages) == 1

    default, messages, _ = await dropped_by(make_model(provider, name), path)
    assert messages == []
    assert default == chosen


@pytest.mark.parametrize("provider, path", CASES)
async def test_none_is_not_a_value(provider, path):
    model = make_model(provider, config={"temperature": None, "top_p": None})
    _, messages, _ = await dropped_by(model, path)
    assert messages == []


@pytest.mark.parametrize("provider, path", CASES)
async def test_models_that_take_sampling_are_unaffected(provider, path):
    model = make_model(provider, "gpt-4o", temperature=0.2, top_p=0.5)
    payload, messages, _ = await dropped_by(model, path)
    assert messages == []
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.5


@pytest.mark.parametrize(
    "provider", ["openai", "openai-compatible", "openrouter", "azure"]
)
async def test_call_value_replaces_the_instance_value(provider):
    model = make_model(provider, temperature=0.2)
    _, messages, _ = await dropped_by(model, "sync", temperature=1.0)
    assert messages == []
    _, messages, _ = await dropped_by(model, "sync", temperature=0.7)
    assert "dropping temperature=0.7 and using" in messages[0]


@pytest.mark.parametrize("path", ["sync", "async"])
async def test_response_format_retry_warns_once(path):
    def reject_json_mode(payload):
        if "response_format" in payload:
            message = "'response_format.type' must be 'json_schema' or 'text'"
            return httpx.Response(400, json={"error": {"message": message}})
        return httpx.Response(200, json=COMPLETION)

    model = make_model(
        "openai-compatible",
        handler=reject_json_mode,
        temperature=0.2,
        structured={"type": "json"},
    )
    _, messages, _ = await dropped_by(model, path)
    assert len(model.sent) == 2
    assert len(messages) == 1


@pytest.mark.parametrize("name", ["o3-mini", "gpt-5-chat-latest", "openai/gpt-5"])
async def test_openrouter_langchain_sends_sampling(name):
    model = make_model("openrouter", name, temperature=0.2, top_p=0.5)
    payload, messages, _ = await dropped_by(model, "langchain")
    assert messages == []
    assert (payload["temperature"], payload["top_p"]) == (0.2, 0.5)


@pytest.mark.parametrize("provider", ["azure", "azure-v1"])
async def test_azure_langchain_override(provider):
    """GPT-6 drops an override; the older reasoning models send it."""
    gpt6 = make_model(provider, "gpt-6", temperature=0.4)
    payload, messages, _ = await dropped_by(gpt6, "langchain", temperature=0.2)
    assert "temperature" not in payload
    assert len(messages) == 1
    assert "dropping temperature=0.2 and using" in messages[0]

    o3 = make_model(provider, "o3-mini", temperature=0.4, top_p=0.5)
    payload, messages, _ = await dropped_by(o3, "langchain", temperature=0.2)
    assert payload["temperature"] == 0.2
    assert len(messages) == 1
    assert "dropping top_p=0.5 and using" in messages[0]


@pytest.mark.parametrize("temperature", [0.2, 0])
async def test_openrouter_warns_when_langchain_drops_temperature(temperature):
    """ChatOpenAI itself removes the temperature for a bare gpt-5 name."""
    model = make_model("openrouter", "gpt-5", temperature=temperature, top_p=0.5)
    payload, messages, files = await dropped_by(model, "langchain")
    assert "temperature" not in payload
    assert payload["top_p"] == 0.5
    assert len(messages) == 1
    assert f"dropping temperature={temperature} and using" in messages[0]
    assert "'gpt-5'" in messages[0]
    assert files == [__file__]


@pytest.mark.parametrize("config", [{}, {"temperature": 1.0}, {"temperature": None}])
async def test_openrouter_langchain_default_temperature_is_quiet(config):
    model = make_model("openrouter", "gpt-5", config=config)
    _, messages, _ = await dropped_by(model, "langchain")
    assert messages == []


async def test_azure_v1_warns_when_langchain_drops_the_override():
    model = make_model("azure-v1", "gpt-5")
    payload, messages, files = await dropped_by(model, "langchain", temperature=0.2)
    assert "temperature" not in payload
    assert len(messages) == 1
    assert "dropping temperature=0.2 and using" in messages[0]
    assert files == [__file__]


@pytest.mark.parametrize(
    "provider, name, overrides",
    [
        ("azure", "gpt-5", {"temperature": 0.2}),
        ("azure-v1", "gpt-5-chat-latest", {"temperature": 0.2}),
        ("azure-v1", "gpt-5", {"temperature": 0.2, "reasoning_effort": "none"}),
    ],
)
async def test_azure_langchain_override_that_is_sent_is_quiet(provider, name, overrides):
    model = make_model(provider, name)
    payload, messages, _ = await dropped_by(model, "langchain", **overrides)
    assert payload["temperature"] == 0.2
    assert messages == []


@pytest.mark.parametrize("temperature", [1, None])
async def test_azure_v1_langchain_quiet_override(temperature):
    model = make_model("azure-v1", "gpt-5", temperature=0.4)
    _, messages, _ = await dropped_by(model, "langchain", temperature=temperature)
    assert messages == []
