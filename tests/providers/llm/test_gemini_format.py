"""Shared Gemini wire contract exercised through both provider classes."""

import json

import httpx
import pytest

from esperanto.common_types import Tool, ToolFunction

from .fake_stream import serve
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
    assert len(contents) == 2
    assert [part["functionResponse"]["name"] for part in contents[1]["parts"]] == [
        "weather",
        "time",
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
    if stream:
        serve(model, [f"data: {json.dumps(data)}\n\n"])
    else:
        response = httpx.Response(200, json=data)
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
    serve(model, [body])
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
    if stream:
        serve(model, [f"data: {json.dumps(data)}\n\n"])
    else:
        response = httpx.Response(200, json=data)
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
    serve(model, [body])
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


_SKIP = "skip_thought_signature_validator"


def _call_part(name, signature=None):
    part = {"functionCall": {"name": name, "args": {}}}
    return {**part, "thoughtSignature": signature} if signature else part


def _capture(model, events, stream):
    """Answer every request with ``events`` and record the request bodies."""
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if stream:
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            return httpx.Response(200, text=body)
        return httpx.Response(200, json=events[0])

    transport = httpx.MockTransport(respond)
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)
    return requests


async def _tool_calls(model, messages, use_async, stream):
    if use_async:
        result = await model.achat_complete(messages, stream=stream)
        chunks = [chunk async for chunk in result] if stream else []
    else:
        result = model.chat_complete(messages, stream=stream)
        chunks = list(result) if stream else []
    if stream:
        return [c for chunk in chunks for c in chunk.choices[0].delta.tool_calls or []]
    return result.choices[0].message.tool_calls


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("dump", [False, True], ids=["object", "dict"])
async def test_signature_returns_on_the_part_that_carried_it(
    model, use_async, stream, dump
):
    model._config["model_name"] = "gemini-3.8-flash"
    parts = [_call_part("weather", "SIG+/="), _call_part("time"), _call_part("news", "B")]
    groups = [parts[:1], parts[1:]] if stream else [parts]
    requests = _capture(model, [_thought_response(group) for group in groups], stream)
    question = {"role": "user", "content": "weather?"}

    calls = await _tool_calls(model, [question], use_async, stream)
    assert [call.index for call in calls] == ([0, 1, 2] if stream else [None] * 3)
    assert calls[1].metadata is None
    if dump:
        calls = [json.loads(call.model_dump_json()) for call in calls]
    history = [question, {"role": "assistant", "tool_calls": calls}]
    await _tool_calls(model, history, use_async, stream)

    assert requests[1]["contents"][1]["parts"] == parts


@pytest.mark.parametrize(
    "model_name, expected",
    [
        ("gemini-3-flash", _SKIP),
        ("gemini-3.8-flash", _SKIP),
        ("gemini-4-pro", _SKIP),
        ("gemini-flash-latest", _SKIP),
        ("gemini-10-pro", _SKIP),
        ("gemini-2.5-flash", _SKIP),
        ("gemini-2.5-pro", _SKIP),
        ("gemini-2.5-flash-lite", None),
        ("models/gemini-2.0-flash", None),
        ("gemini-1.5-pro", None),
        ("gemma-3-27b-it", None),
    ],
)
@pytest.mark.parametrize("metadata", [None, {}, {"thought_signature": ""}, {"other": 1}])
def test_history_without_signature(model, model_name, expected, metadata):
    model._config["model_name"] = model_name
    function = {"name": "weather", "arguments": "{}"}
    calls = [
        {"id": f"call_{i}", "function": function, "metadata": metadata} for i in range(2)
    ]
    contents, _ = model._format_messages([{"role": "assistant", "tool_calls": calls}])
    first, second = contents[0]["parts"]
    assert first.get("thoughtSignature") == expected
    assert "thoughtSignature" not in second


@pytest.mark.parametrize("metadata", ["SIG", ["SIG"], {"thought_signature": 1}])
def test_malformed_signature_rejected_before_request(model, metadata):
    call = {"id": "c", "function": {"name": "f", "arguments": "{}"}, "metadata": metadata}
    with pytest.raises(ValueError, match="metadata"):
        model.chat_complete([{"role": "assistant", "tool_calls": [call]}])
    model.client.post.assert_not_called()


def test_parallel_results_of_one_function_follow_the_order_of_the_calls(model):
    """The request has no call id, so the order is what links result and call."""

    def turn(*ids):
        function = {"name": "weather", "arguments": "{}"}
        return {"role": "assistant", "tool_calls": [{"id": i, "function": function} for i in ids]}

    def result(call_id, city):
        return {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"city": city})}

    contents, _ = model._format_messages(
        [
            turn("a", "b"),
            result("b", "Tokyo"),
            result("a", "Paris"),
            turn("b", "a"),  # ids used again in a later turn
            result("a", "Lima"),
            result("b", "Oslo"),
        ]
    )
    assert [
        [part["functionResponse"]["response"]["city"] for part in item["parts"]]
        for item in contents
        if item["role"] == "user"
    ] == [["Paris", "Tokyo"], ["Oslo", "Lima"]]


def test_only_consecutive_tool_results_share_a_message(model):
    def result(name):
        return {"role": "tool", "name": name, "content": "{}"}

    contents, _ = model._format_messages(
        [
            result("a"),
            {"role": "system", "content": "guidance"},
            result("b"),
            {"role": "user", "content": "and now?"},
            result("c"),
        ]
    )
    assert [
        [part.get("functionResponse", {}).get("name") for part in item["parts"]]
        for item in contents
    ] == [["a", "b"], [None], ["c"]]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("usage_metadata", "expected_prompt", "expected_completion", "expected_total"),
    [
        (
            {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 300,
                "totalTokenCount": 330,
            },
            10,
            320,
            330,
        ),
        (
            {"promptTokenCount": 10, "candidatesTokenCount": 20, "totalTokenCount": 30},
            10,
            20,
            30,
        ),
        (
            {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": None,
                "totalTokenCount": 30,
            },
            10,
            20,
            30,
        ),
        (
            {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 0,
                "totalTokenCount": 30,
            },
            10,
            20,
            30,
        ),
        (
            {
                "promptTokenCount": 10,
                "thoughtsTokenCount": 50,
                "totalTokenCount": 60,
            },
            10,
            50,
            60,
        ),
        (
            {
                "promptTokenCount": 10,
                "candidatesTokenCount": None,
                "thoughtsTokenCount": 50,
                "totalTokenCount": 60,
            },
            10,
            50,
            60,
        ),
        (
            {
                "promptTokenCount": None,
                "candidatesTokenCount": 20,
                "totalTokenCount": None,
            },
            0,
            20,
            0,
        ),
    ],
)
async def test_completion_tokens_include_thinking_tokens(
    model, use_async, usage_metadata, expected_prompt, expected_completion, expected_total
):
    data = {**_thought_response([{"text": "Paris"}]), "usageMetadata": usage_metadata}
    response = httpx.Response(200, json=data)
    model.client.post.return_value = response
    model.async_client.post.return_value = response
    messages = [{"role": "user", "content": "capital of France?"}]
    result = (
        await model.achat_complete(messages)
        if use_async
        else model.chat_complete(messages)
    )
    assert result.usage.prompt_tokens == expected_prompt
    assert result.usage.completion_tokens == expected_completion
    assert result.usage.total_tokens == expected_total


def test_negative_candidates_token_count_is_not_hidden_by_thinking_tokens(model):
    from pydantic import ValidationError

    data = {
        **_thought_response([{"text": "Paris"}]),
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": -1,
            "thoughtsTokenCount": 300,
            "totalTokenCount": 309,
        },
    }
    with pytest.raises(ValidationError):
        model._normalize_response(data)
