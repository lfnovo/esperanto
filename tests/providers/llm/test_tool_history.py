"""A returned tool call can be replayed without a manual dict conversion."""

import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from esperanto.common_types import FunctionCall, ToolCall
from esperanto.factory import AIFactory

from .test_structured_output_parity import PARITY_PROVIDERS


def test_history_matrix_covers_registered_providers():
    assert {name.replace("_", "-") for name, _, _ in PARITY_PROVIDERS} == set(
        AIFactory._provider_modules["language"]
    )


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "name,builder,reply", PARITY_PROVIDERS, ids=[p[0] for p in PARITY_PROVIDERS]
)
@pytest.mark.asyncio
async def test_tool_call_history(name, builder, reply, use_async):
    model = builder(reply)
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    call = ToolCall(
        id="call_1",
        index=3,
        function=FunctionCall(name="weather", arguments='{"city":"Paris"}'),
    )
    wire = call.model_dump(exclude={"index", "metadata"})
    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as model.client:
        async with httpx.AsyncClient(transport=transport) as model.async_client:
            sdk_call = SimpleNamespace(
                id=call.id, function=SimpleNamespace(**wire["function"])
            )
            # A call from Gemini, replayed on any provider, as object and as dict
            signed = call.model_copy(update={"metadata": {"thought_signature": "SIG"}})
            for item in (wire, call, sdk_call, call.model_dump(), signed, signed.model_dump()):
                messages = [
                    {"role": "user", "content": "Temperature?"},
                    {"role": "assistant", "content": "", "tool_calls": [item]},
                    {"role": "tool", "tool_call_id": call.id, "content": '{"temp":22}'},
                ]
                before = deepcopy(messages)
                if use_async:
                    await model.achat_complete(messages)
                else:
                    model.chat_complete(messages)
                assert messages == before

    original, replay, sdk_replay, dumped, signed_replay, signed_dumped = requests
    assert replay == sdk_replay == dumped == original
    assert signed_replay == signed_dumped
    if name in ("google", "vertex"):
        part = signed_replay["contents"][1]["parts"][0]
        assert part.pop("thoughtSignature") == "SIG"
    assert signed_replay == original
    if name in ("google", "vertex"):
        assert replay["contents"][1]["parts"][0]["functionCall"] == {
            "name": "weather",
            "args": {"city": "Paris"},
        }
    elif name == "anthropic":
        assert replay["messages"][1]["content"][0] == {
            "type": "tool_use",
            "id": call.id,
            "name": "weather",
            "input": {"city": "Paris"},
        }
    elif name == "ollama":
        assert replay["messages"][1]["tool_calls"] == [
            {"function": {"name": "weather", "arguments": {"city": "Paris"}}}
        ]
    else:
        assert replay["messages"][1]["tool_calls"] == [wire]


@pytest.mark.asyncio
async def test_ollama_rejects_missing_history_before_normalizing():
    _, builder, reply = next(p for p in PARITY_PROVIDERS if p[0] == "ollama")
    model = builder(reply)
    with pytest.raises(ValueError, match="Messages cannot be empty"):
        model.chat_complete(None)
    with pytest.raises(ValueError, match="Messages cannot be empty"):
        await model.achat_complete(None)


@pytest.mark.parametrize("name", ["anthropic", "cohere"])
def test_provider_formatters_accept_sdk_objects(name):
    _, builder, reply = next(p for p in PARITY_PROVIDERS if p[0] == name)
    model = builder(reply)
    format_messages = model._prepare_messages if name == "anthropic" else model._format_messages
    function = {"name": "weather", "arguments": "{}"}
    sdk_call = SimpleNamespace(id="call_1", function=SimpleNamespace(**function))
    wire = {"id": "call_1", "function": function, "type": "function"}

    def history(call):
        return [{"role": "assistant", "tool_calls": [call]}]

    assert format_messages(history(sdk_call)) == format_messages(history(wire))
    with pytest.raises(TypeError, match="tool call"):
        format_messages(history(object()))
