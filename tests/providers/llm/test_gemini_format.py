"""Shared Gemini wire contract exercised through both provider classes."""

import pytest

from esperanto.common_types import Tool, ToolFunction

from .test_structured_output_parity import (
    _build_google,
    _build_vertex,
    _google_response,
)


@pytest.fixture(params=[_build_google, _build_vertex], ids=["google", "vertex"])
def model(request):
    return request.param(_google_response("answer"))


def test_generation_config_omits_unset_sampling(model):
    model.temperature = None
    model.top_p = None
    model.chat_complete([{"role": "user", "content": "hello"}])
    config = model.client.post.call_args.kwargs["json"]["generationConfig"]
    assert "temperature" not in config
    assert "topP" not in config
    assert model._create_generation_config(temperature=0)["temperature"] == 0


def test_tools_and_choice(model):
    tool = Tool(
        function=ToolFunction(name="weather", description="Forecast", parameters={})
    )
    declarations = model._convert_tools_to_gemini([tool])[0]["function_declarations"]
    assert declarations == [
        {"name": "weather", "description": "Forecast", "parameters": {}}
    ]
    choice = {"type": "function", "function": {"name": "weather"}}
    assert model._convert_tool_choice_to_gemini(choice) == {
        "function_calling_config": {
            "mode": "ANY",
            "allowed_function_names": ["weather"],
        }
    }


def test_history_mapping(model):
    messages = [
        {"role": "system", "content": "guidance"},
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "weather", "content": '{"temp": 22}'},
    ]
    contents, system = model._format_messages(messages)
    assert system == {"parts": [{"text": "guidance"}]}
    assert contents[1]["parts"] == [{"functionCall": {"name": "weather", "args": {}}}]
    assert contents[2]["parts"] == [
        {"functionResponse": {"name": "weather", "response": {"temp": 22}}}
    ]


def test_completion_and_chunk_mapping(model):
    data = _google_response("partial")
    data["candidates"][0]["finishReason"] = "MAX_TOKENS"
    choice = model._normalize_response(data).choices[0]
    chunk = model._normalize_chunk(data).choices[0]
    assert choice.message.content == chunk.delta.content == "partial"
    assert choice.finish_reason == chunk.finish_reason == "length"
