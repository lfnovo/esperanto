"""What a caller who names no OpenAI model sends."""

import json

import httpx
import pytest

from esperanto import AIFactory
from esperanto.common_types import Tool

MESSAGES = [{"role": "user", "content": "Weather in Paris?"}]
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
RESPONSE = {
    "id": "x",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-5.4-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Sunny"},
            "finish_reason": "stop",
        }
    ],
}

CHUNK = {
    "id": "x",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "gpt-5.4-mini",
    "choices": [{"index": 0, "delta": {"content": "Sunny"}, "finish_reason": None}],
}


@pytest.fixture
def sent():
    return []


@pytest.fixture
def make_model(sent, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def respond(request):
        payload = json.loads(request.content)
        sent.append(payload)
        if payload.get("stream"):
            return httpx.Response(200, text=f"data: {json.dumps(CHUNK)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json=RESPONSE)

    def make(model_name=None, **config):
        model = AIFactory.create_language("openai", model_name, config=config)
        transport = httpx.MockTransport(respond)
        model.client = httpx.Client(transport=transport)
        model.async_client = httpx.AsyncClient(transport=transport)
        return model

    return make


async def _call(model, path, **kwargs):
    if path == "sync":
        model.chat_complete(MESSAGES, **kwargs)
    elif path == "async":
        await model.achat_complete(MESSAGES, **kwargs)
    elif path == "stream":
        list(model.chat_complete(MESSAGES, stream=True, **kwargs))
    else:
        async for _ in await model.achat_complete(MESSAGES, stream=True, **kwargs):
            pass


@pytest.mark.parametrize("model_name", [None, ""])
@pytest.mark.parametrize("path", ["sync", "async", "stream", "astream"])
async def test_default_model_is_sent_with_tools(make_model, sent, path, model_name):
    await _call(make_model(model_name), path, tools=[Tool(**TOOL)])

    (payload,) = sent
    assert payload["model"] == "gpt-5.4-mini"
    assert payload["tools"][0]["function"]["name"] == "get_weather"
    assert "temperature" not in payload
    assert "top_p" not in payload


async def test_token_limit_uses_the_name_the_default_model_accepts(make_model, sent):
    await _call(make_model(max_tokens=100), "sync")

    assert sent[0]["max_completion_tokens"] == 100
    assert "max_tokens" not in sent[0]


async def test_dropped_temperature_warns_on_the_default_model(make_model, sent):
    with pytest.warns(UserWarning, match="temperature"):
        await _call(make_model(temperature=0), "sync")

    assert "temperature" not in sent[0]


def test_langchain_uses_the_default_model(make_model):
    pytest.importorskip("langchain_openai")

    payload = make_model().to_langchain()._get_request_payload("hi")

    assert payload["model"] == "gpt-5.4-mini"
    assert "top_p" not in payload


async def test_named_model_is_kept(make_model, sent):
    await _call(make_model("gpt-4o-mini", temperature=0), "sync")

    assert sent[0]["model"] == "gpt-4o-mini"
    assert sent[0]["temperature"] == 0
