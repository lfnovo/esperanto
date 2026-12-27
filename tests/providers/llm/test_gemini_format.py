"""Shared Gemini wire contract exercised through both provider classes."""

import json

import httpx
import pytest

from esperanto.common_types import Tool, ToolFunction

from .test_structured_output_parity import (
    CAPITAL_JSON,
    Capital,
    _build_anthropic,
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
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 22}'},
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


def test_unknown_role_rejected_before_request(model):
    with pytest.raises(ValueError, match="developer"):
        model.chat_complete([{"role": "developer", "content": "instructions"}])
    model.client.post.assert_not_called()


@pytest.mark.parametrize("build", [_build_google, _build_vertex, _build_anthropic])
def test_system_instructions_preserve_order(build):
    provider = build({})
    messages = [
        {"role": "system", "content": "first"},
        {"role": "user", "content": "hello"},
        {"role": "system", "content": "second"},
    ]
    if provider.provider == "anthropic":
        system, _ = provider._prepare_messages(messages)
    else:
        _, instruction = provider._format_messages(messages)
        system = instruction["parts"][0]["text"]
    assert system == "first\n\nsecond"


def test_tool_results_match_by_id_across_out_of_order_responses(model):
    def call(name):
        return {"functionCall": {"name": name, "args": {}}}

    response = {"candidates": [{"content": {"parts": [call("weather"), call("time")]}}]}
    calls = model._normalize_response(response).choices[0].message.tool_calls
    contents, _ = model._format_messages(
        [
            {"role": "assistant", "tool_calls": calls},
            {
                "role": "tool",
                "tool_call_id": calls[1].id,
                "name": "wrong",
                "content": "{}",
            },
            {"role": "tool", "tool_call_id": calls[0].id, "content": "{}"},
            {
                "role": "tool",
                "tool_call_id": "unmatched",
                "name": "fallback",
                "content": "{}",
            },
            {"role": "tool", "tool_call_id": "legacy", "content": "{}"},
        ]
    )
    assert [item["parts"][0]["functionResponse"]["name"] for item in contents[1:]] == [
        "time",
        "weather",
        "fallback",
        "legacy",
    ]


@pytest.mark.parametrize(
    "reason",
    [
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
        "OTHER",
        "NEW_REASON",
        "STOP",
        "MAX_TOKENS",
    ],
)
def test_finish_only_candidate(model, reason):
    data = {"candidates": [{"finishReason": reason}]}
    expected = {
        "OTHER": "other",
        "NEW_REASON": "new_reason",
        "STOP": "stop",
        "MAX_TOKENS": "length",
    }.get(reason, "content_filter")
    assert model._normalize_response(data).choices[0].finish_reason == expected
    assert model._normalize_chunk(data).choices[0].finish_reason == expected


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
async def test_safety_through_public_api(model, use_async, stream, blocked):
    data = (
        {"promptFeedback": {"blockReason": "SAFETY"}}
        if blocked
        else {"candidates": [{"finishReason": "SAFETY"}]}
    )
    response = (
        httpx.Response(200, text=f"data: {json.dumps(data)}\n\n")
        if stream and model.provider == "google"
        else httpx.Response(200, json=data)
    )
    model.client.post.return_value = response
    model.async_client.post.return_value = response
    messages = [{"role": "user", "content": "test"}]

    async def request():
        if use_async:
            result = await model.achat_complete(messages, stream=stream)
            if stream:
                (result,) = [chunk async for chunk in result]
        else:
            result = model.chat_complete(messages, stream=stream)
            if stream:
                (result,) = list(result)
        return result.choices[0].finish_reason

    if blocked:
        with pytest.raises(RuntimeError, match="SAFETY"):
            await request()
    else:
        assert await request() == "content_filter"


def test_anthropic_native_system_blocks_keep_metadata():
    block = {"type": "text", "text": "second", "cache_control": {"type": "ephemeral"}}
    system, _ = _build_anthropic({})._prepare_messages(
        [
            {"role": "system", "content": "first"},
            {"role": "system", "content": [block]},
        ]
    )
    assert system == [{"type": "text", "text": "first"}, block]


def test_metadata_only_chunk_is_not_a_blocked_prompt(model):
    assert model._normalize_chunk({"usageMetadata": {"totalTokenCount": 1}}) is None
    with pytest.raises(RuntimeError, match="no candidates"):
        model._normalize_response({"candidates": []})


@pytest.mark.parametrize("use_async", [False, True])
async def test_google_stream_remembers_earlier_function_call(use_async):
    model = _build_google({})
    parts = [{"functionCall": {"name": "weather", "args": {}}}]
    events = [{"content": {"parts": parts}}, {"finishReason": "STOP"}]
    body = "".join(
        "data: " + json.dumps({"candidates": [item]}) + "\n\n" for item in events
    )
    response = httpx.Response(200, text=body)
    model.client.post.return_value = response
    model.async_client.post.return_value = response
    messages = [{"role": "user", "content": "weather?"}]
    if use_async:
        stream = await model.achat_complete(messages, stream=True)
        first, last = [chunk async for chunk in stream]
    else:
        first, last = model.chat_complete(messages, stream=True)
    assert first.choices[0].delta.tool_calls[0].function.name == "weather"
    assert last.choices[0].finish_reason == "tool_calls"
    assert not last.choices[0].delta.tool_calls


@pytest.mark.parametrize("value", [42, ["a"], False, None, "yes", {"ok": True}])
def test_function_response_is_an_object(model, value):
    messages, _ = model._format_messages(
        [{"role": "tool", "tool_call_id": "weather", "content": json.dumps(value)}]
    )
    result = messages[0]["parts"][0]["functionResponse"]["response"]
    assert result == (value if isinstance(value, dict) else {"result": value})


@pytest.mark.parametrize(
    "reason, expected",
    [("SAFETY", "content_filter"), ("MAX_TOKENS", "length"), ("STOP", "tool_calls")],
)
def test_terminal_reason_with_tool_calls(model, reason, expected):
    parts = [{"functionCall": {"name": "weather", "args": {}}}]
    data = {"candidates": [{"finishReason": reason, "content": {"parts": parts}}]}
    assert model._normalize_response(data).choices[0].finish_reason == expected
    assert model._normalize_chunk(data).choices[0].finish_reason == expected
    terminal = {"candidates": [{"finishReason": reason}]}
    assert model._normalize_chunk(terminal, seen_tools=True).choices[0].finish_reason == expected


def _thought_response(parts):
    return {
        "candidates": [
            {"content": {"parts": parts, "role": "model"}, "finishReason": "STOP"}
        ]
    }


_THOUGHT = {"text": "the user asks about France...", "thought": True}


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_thought_parts_stay_out_of_content(model, use_async, stream):
    data = _thought_response([_THOUGHT, {"text": "Paris"}])
    response = (
        httpx.Response(200, text=f"data: {json.dumps(data)}\n\n")
        if stream and model.provider == "google"
        else httpx.Response(200, json=data)
    )
    model.client.post.return_value = response
    model.async_client.post.return_value = response
    messages = [{"role": "user", "content": "capital of France?"}]
    if use_async:
        result = await model.achat_complete(messages, stream=stream)
        chunks = [chunk async for chunk in result] if stream else None
    else:
        result = model.chat_complete(messages, stream=stream)
        chunks = list(result) if stream else None
    if stream:
        assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Paris"
    else:
        message = result.choices[0].message
        assert message.content == message.cleaned_content == "Paris"


async def test_google_stream_thought_only_chunk_emits_no_text():
    model = _build_google({})
    events = [
        {"content": {"parts": [_THOUGHT]}},
        {"content": {"parts": [{"text": "Paris"}]}, "finishReason": "STOP"},
    ]
    body = "".join(
        "data: " + json.dumps({"candidates": [item]}) + "\n\n" for item in events
    )
    model.client.post.return_value = httpx.Response(200, text=body)
    chunks = list(
        model.chat_complete([{"role": "user", "content": "hi"}], stream=True)
    )
    assert [c.choices[0].delta.content for c in chunks] == ["Paris"]


def test_thought_only_parts_yield_no_content(model):
    data = _thought_response([_THOUGHT])
    assert model._normalize_response(data).choices[0].message.content is None
    chunk = {"candidates": [{"content": {"parts": [_THOUGHT]}}]}
    assert model._normalize_chunk(chunk) is None


def test_structured_output_ignores_thought_parts(model):
    model.client.post.return_value = httpx.Response(
        200, json=_thought_response([_THOUGHT, {"text": CAPITAL_JSON}])
    )
    model.structured = {"type": "json_schema", "schema": Capital}
    response = model.chat_complete([{"role": "user", "content": "capital?"}])
    assert response.choices[0].message.content == CAPITAL_JSON
    assert isinstance(response.structured, Capital)
