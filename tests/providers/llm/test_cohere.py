"""Test cases for the Cohere language model provider."""

from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import BaseModel

from esperanto.common_types import (
    ChatCompletion,
    ChatCompletionChunk,
    StructuredOutputValidationError,
    Tool,
    ToolFunction,
)
from esperanto.providers.llm.cohere import CohereLanguageModel

from .fake_stream import cohere_events, serve

NON_STREAM_RESPONSE = {
    "id": "chat-123",
    "message": {
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello there!"}],
    },
    "finish_reason": "COMPLETE",
    "usage": {"tokens": {"input_tokens": 12, "output_tokens": 5}},
}

TOOL_RESPONSE = {
    "id": "chat-456",
    "message": {
        "role": "assistant",
        "tool_plan": "I will check the weather.",
        "tool_calls": [
            {
                "id": "tc-1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
            }
        ],
    },
    "finish_reason": "TOOL_CALL",
    "usage": {"tokens": {"input_tokens": 20, "output_tokens": 8}},
}

STREAM_LINES = [
    'data: {"type":"message-start","id":"chat-789"}\n',
    'data: {"type":"content-start","index":0,"delta":{"message":{"content":{"type":"text","text":""}}}}\n',
    'data: {"type":"content-delta","index":0,"delta":{"message":{"content":{"text":"Hello"}}}}\n',
    'data: {"type":"content-delta","index":0,"delta":{"message":{"content":{"text":" world"}}}}\n',
    'data: {"type":"content-end","index":0}\n',
    'data: {"type":"message-end","delta":{"finish_reason":"COMPLETE"}}\n',
]


def _make_model(response_data=NON_STREAM_RESPONSE, config=None):
    # Avoid creating real httpx clients we immediately discard for mocks.
    with patch.object(CohereLanguageModel, "_create_http_clients", lambda self: None):
        model = CohereLanguageModel(
            model_name="command-a-03-2025", api_key="test-key", config=config or {}
        )

    def post(url, **kwargs):
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = response_data
        resp.iter_text = Mock(return_value=iter(STREAM_LINES))

        async def aiter_text():
            for line in STREAM_LINES:
                yield line

        resp.aiter_text = Mock(return_value=aiter_text())
        return resp

    async def apost(url, **kwargs):
        return post(url, **kwargs)

    mock_client = Mock()
    mock_async_client = AsyncMock()
    mock_client.post.side_effect = post
    mock_async_client.post.side_effect = apost
    model.client = mock_client
    model.async_client = mock_async_client
    return model


def _weather_tool():
    return Tool(
        type="function",
        function=ToolFunction(
            name="get_weather",
            description="Get weather for a city",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        ),
    )


class TestCohereLanguageModel:
    def test_initialization(self):
        model = CohereLanguageModel(model_name="command-a-03-2025", api_key="test-key", config={})
        assert model.api_key == "test-key"
        assert model.provider == "cohere"
        assert model.base_url == "https://api.cohere.com"

    def test_missing_api_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="Cohere API key not found"):
                CohereLanguageModel(model_name="command-a-03-2025", api_key=None, config={})

    def test_env_var(self):
        with patch.dict("os.environ", {"COHERE_API_KEY": "env-key"}):
            model = CohereLanguageModel(model_name="command-a-03-2025", api_key=None, config={})
            assert model.api_key == "env-key"

    def test_default_model(self):
        model = CohereLanguageModel(api_key="test-key", config={})
        assert model.get_model_name() == "command-a-03-2025"

    def test_headers(self):
        model = CohereLanguageModel(model_name="command-a-03-2025", api_key="secret", config={})
        headers = model._get_headers()
        assert headers["Authorization"] == "Bearer secret"

    def test_chat_complete(self):
        model = _make_model()
        response = model.chat_complete([{"role": "user", "content": "Hi"}])

        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content == "Hello there!"
        assert response.choices[0].finish_reason == "stop"
        assert response.usage.prompt_tokens == 12
        assert response.usage.completion_tokens == 5

        url = model.client.post.call_args[0][0]
        assert url == "https://api.cohere.com/v2/chat"

    def test_payload_uses_p_not_top_p(self):
        model = _make_model()
        model.chat_complete(
            [{"role": "user", "content": "Hi"}], temperature=0.5, top_p=0.8, max_tokens=100
        )
        payload = model.client.post.call_args[1]["json"]
        assert payload["model"] == "command-a-03-2025"
        assert payload["temperature"] == 0.5
        assert payload["p"] == 0.8
        assert "top_p" not in payload
        assert payload["max_tokens"] == 100

    def test_documents_passthrough(self):
        docs = [{"id": "doc1", "data": {"text": "Paris is in France"}}]
        model = _make_model(config={"documents": docs})
        model.chat_complete([{"role": "user", "content": "Where is Paris?"}])
        payload = model.client.post.call_args[1]["json"]
        assert payload["documents"] == docs

    def test_tool_conversion(self):
        model = _make_model()
        cohere_tools = model._convert_tools_to_cohere([_weather_tool()])
        assert cohere_tools[0]["type"] == "function"
        assert cohere_tools[0]["function"]["name"] == "get_weather"
        assert "parameters" in cohere_tools[0]["function"]

    @pytest.mark.parametrize("async_call", [False, True])
    @pytest.mark.parametrize(
        "choice,expected,names",
        [
            ({"type": "function", "function": {"name": "get_weather"}}, "REQUIRED", ["get_weather"]),
            ("required", "REQUIRED", ["get_time", "get_weather"]),
            ("none", "NONE", ["get_time", "get_weather"]),
        ],
    )
    async def test_tool_choice_payload(self, async_call, choice, expected, names):
        model = _make_model()
        clock = Tool(function=ToolFunction(name="get_time", description="Get time", parameters={"type": "object"}))
        tools = [clock, _weather_tool()]
        messages = [{"role": "user", "content": "Weather in Tokyo?"}]
        if async_call:
            await model.achat_complete(messages, tools=tools, tool_choice=choice)
            client = model.async_client
        else:
            model.chat_complete(messages, tools=tools, tool_choice=choice)
            client = model.client

        payload = client.post.call_args.kwargs["json"]
        assert payload["tool_choice"] == expected
        assert [tool["function"]["name"] for tool in payload["tools"]] == names
        assert [tool.function.name for tool in tools] == ["get_time", "get_weather"]

    @pytest.mark.parametrize("async_call", [False, True])
    @pytest.mark.parametrize(
        "choice,error",
        [
            ({"type": "function", "function": {"name": "unknown_tool"}}, "unknown_tool"),
            ({"type": "function", "function": None}, "function name"),
            ({"type": "function", "function": {"name": ""}}, "function name"),
            ({"type": "function"}, "function name"),
            ({}, "function name"),
            ({"unexpected": True}, "function name"),
            ({"name": "get_weather"}, "function name"),
            ({"type": "tool", "name": "unknown_tool"}, "function name"),
        ],
    )
    async def test_invalid_named_tool_choice(self, async_call, choice, error):
        model = _make_model()
        messages = [{"role": "user", "content": "Hi"}]
        with pytest.raises(ValueError, match=error):
            if async_call:
                await model.achat_complete(messages, tools=[_weather_tool()], tool_choice=choice)
            else:
                model.chat_complete(messages, tools=[_weather_tool()], tool_choice=choice)
        model.client.post.assert_not_called()
        model.async_client.post.assert_not_called()

    def test_named_tool_keeps_matching_definitions_in_order(self):
        model = _make_model()
        first = _weather_tool()
        clock = Tool(function=ToolFunction(name="get_time", description="Get time"))
        last = Tool(function=ToolFunction(name="get_weather", description="Get forecast"))
        model.chat_complete(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            tools=[first, clock, last],
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )

        sent = model.client.post.call_args.kwargs["json"]["tools"]
        assert [tool["function"]["description"] for tool in sent] == [
            first.function.description,
            last.function.description,
        ]

    def test_tool_choice_conversion(self):
        model = _make_model()
        assert model._convert_tool_choice_to_cohere("auto") is None
        assert model._convert_tool_choice_to_cohere("required") == "REQUIRED"
        assert model._convert_tool_choice_to_cohere("none") == "NONE"

    def test_tool_calling_response(self):
        model = _make_model(response_data=TOOL_RESPONSE)
        response = model.chat_complete(
            [{"role": "user", "content": "Weather in Tokyo?"}], tools=[_weather_tool()]
        )
        tool_calls = response.choices[0].message.tool_calls
        assert tool_calls is not None
        assert tool_calls[0].function.name == "get_weather"
        assert tool_calls[0].function.arguments == '{"city": "Tokyo"}'
        assert response.choices[0].finish_reason == "tool_calls"

    def test_finish_reason_mapping(self):
        model = _make_model()
        assert model._map_finish_reason("COMPLETE") == "stop"
        assert model._map_finish_reason("MAX_TOKENS") == "length"
        assert model._map_finish_reason("TOOL_CALL") == "tool_calls"
        assert model._map_finish_reason("STOP_SEQUENCE") == "stop"
        assert model._map_finish_reason(None) == "stop"

    def test_streaming(self):
        model = _make_model()
        server = serve(model, cohere_events(["Hello", " world"]))
        chunks = list(model.chat_complete([{"role": "user", "content": "Hi"}], stream=True))
        assert str(server.request.url).endswith("/v2/chat")
        assert server.payload["stream"] is True
        # Every chunk carries the id from message-start.
        assert {c.id for c in chunks} == {"cohere-stream-1"}
        assert all(isinstance(c, ChatCompletionChunk) for c in chunks)
        text = "".join(
            c.choices[0].delta.content or "" for c in chunks
        )
        assert text == "Hello world"
        assert len(chunks) == 3
        assert all(chunk.choices[0].finish_reason is None for chunk in chunks[:-1])
        assert chunks[-1].choices[0].finish_reason == "stop"

    def test_tool_message_formatting(self):
        model = _make_model()
        messages = [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "checking",
                "tool_calls": [
                    {"id": "tc-1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "tc-1", "content": "Sunny"},
        ]
        formatted = model._format_messages(messages)
        assert formatted[1]["role"] == "assistant"
        assert formatted[1]["tool_plan"] == "checking"
        assert formatted[1]["tool_calls"][0]["function"]["arguments"] == '{"city":"Tokyo"}'
        assert formatted[2]["role"] == "tool"
        assert formatted[2]["tool_call_id"] == "tc-1"

    @pytest.mark.asyncio
    async def test_achat_complete(self):
        model = _make_model()
        response = await model.achat_complete([{"role": "user", "content": "Hi"}])
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content == "Hello there!"
        model.async_client.post.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_async_streaming(self):
        model = _make_model()
        serve(model, cohere_events(["Hello", " world"]))
        gen = await model.achat_complete([{"role": "user", "content": "Hi"}], stream=True)
        chunks = [c async for c in gen]
        text = "".join(c.choices[0].delta.content or "" for c in chunks)
        assert text == "Hello world"
        assert len(chunks) == 3
        assert all(chunk.choices[0].finish_reason is None for chunk in chunks[:-1])
        assert chunks[-1].choices[0].finish_reason == "stop"


class CityInfo(BaseModel):
    city: str
    country: str


def _structured_response(json_text: str):
    """Build a Cohere v2 native response whose text content is ``json_text``."""
    return {
        "id": "chat-structured",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": json_text}],
        },
        "finish_reason": "COMPLETE",
        "usage": {"tokens": {"input_tokens": 12, "output_tokens": 8}},
    }


class TestCohereStructuredOutput:
    def test_json_schema_pydantic(self):
        model = _make_model(
            response_data=_structured_response('{"city": "Paris", "country": "France"}')
        )
        model.structured = {"type": "json_schema", "schema": CityInfo}

        response = model.chat_complete([{"role": "user", "content": "Capital of France?"}])

        # Request shape: json_object + schema present.
        payload = model.client.post.call_args[1]["json"]
        assert payload["response_format"]["type"] == "json_object"
        # The schema carries additionalProperties: false — added for OpenAI and
        # Anthropic strict modes, and accepted by Cohere (verified live).
        assert payload["response_format"]["schema"] == {
            **CityInfo.model_json_schema(),
            "additionalProperties": False,
        }

        # Parsed structured result is a validated Pydantic instance.
        assert isinstance(response.structured, CityInfo)
        assert response.structured.city == "Paris"
        assert response.structured.country == "France"

    def test_json_schema_dict(self):
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
            "required": ["city", "country"],
        }
        model = _make_model(
            response_data=_structured_response('{"city": "Rome", "country": "Italy"}')
        )
        model.structured = {"type": "json_schema", "schema": schema}

        response = model.chat_complete([{"role": "user", "content": "Capital of Italy?"}])

        payload = model.client.post.call_args[1]["json"]
        assert payload["response_format"]["type"] == "json_object"
        assert payload["response_format"]["schema"] == {
            **schema,
            "additionalProperties": False,
        }
        # The caller's dict is normalized on a copy, never mutated in place.
        assert "additionalProperties" not in schema

        assert response.structured == {"city": "Rome", "country": "Italy"}

    def test_json_object_mode(self):
        model = _make_model(
            response_data=_structured_response('{"city": "Madrid"}')
        )
        model.structured = {"type": "json_object"}

        response = model.chat_complete([{"role": "user", "content": "Give JSON"}])

        payload = model.client.post.call_args[1]["json"]
        assert payload["response_format"] == {"type": "json_object"}
        assert "schema" not in payload["response_format"]
        # json_object mode does not populate the parsed structured attribute.
        assert response.structured is None

    def test_invalid_json_raises(self):
        model = _make_model(response_data=_structured_response("not valid json"))
        model.structured = {"type": "json_schema", "schema": CityInfo}

        with pytest.raises(StructuredOutputValidationError):
            model.chat_complete([{"role": "user", "content": "Capital?"}])

    def test_streaming_schema_mode_raises(self):
        model = _make_model()
        model.structured = {"type": "json_schema", "schema": CityInfo}

        with pytest.raises(ValueError, match="not supported with streaming"):
            model.chat_complete([{"role": "user", "content": "Capital?"}], stream=True)

    @pytest.mark.asyncio
    async def test_streaming_schema_mode_raises_async(self):
        model = _make_model()
        model.structured = {"type": "json_schema", "schema": CityInfo}

        with pytest.raises(ValueError, match="not supported with streaming"):
            await model.achat_complete(
                [{"role": "user", "content": "Capital?"}], stream=True
            )

    @pytest.mark.asyncio
    async def test_json_schema_pydantic_async(self):
        model = _make_model(
            response_data=_structured_response('{"city": "Berlin", "country": "Germany"}')
        )
        model.structured = {"type": "json_schema", "schema": CityInfo}

        response = await model.achat_complete(
            [{"role": "user", "content": "Capital of Germany?"}]
        )

        payload = model.async_client.post.call_args[1]["json"]
        assert payload["response_format"]["type"] == "json_object"
        assert "schema" in payload["response_format"]

        assert isinstance(response.structured, CityInfo)
        assert response.structured.city == "Berlin"
        assert response.structured.country == "Germany"

    def test_structured_with_tools_rejected(self):
        """Cohere rejects response_format + tools; fail clearly client-side."""
        model = _make_model()
        model.structured = {"type": "json_schema", "schema": CityInfo}
        tools = [
            Tool(
                type="function",
                function=ToolFunction(
                    name="get_weather",
                    description="Get weather",
                    parameters={"type": "object", "properties": {}},
                ),
            )
        ]
        with pytest.raises(ValueError, match="combined with tools"):
            model.chat_complete(
                [{"role": "user", "content": "Capital?"}], tools=tools
            )

    def test_structured_with_documents_rejected(self):
        """Cohere rejects response_format + documents (RAG); fail clearly."""
        model = _make_model(config={"documents": [{"text": "some doc"}]})
        model.structured = {"type": "json_schema", "schema": CityInfo}
        with pytest.raises(ValueError, match="combined with documents"):
            model.chat_complete([{"role": "user", "content": "Capital?"}])

    @pytest.mark.asyncio
    async def test_structured_with_tools_rejected_async(self):
        model = _make_model()
        model.structured = {"type": "json_schema", "schema": CityInfo}
        tools = [
            Tool(
                type="function",
                function=ToolFunction(
                    name="get_weather",
                    description="Get weather",
                    parameters={"type": "object", "properties": {}},
                ),
            )
        ]
        with pytest.raises(ValueError, match="combined with tools"):
            await model.achat_complete(
                [{"role": "user", "content": "Capital?"}], tools=tools
            )


def test_cohere_to_langchain_forwards_custom_base_url():
    """A custom base URL is forwarded to ChatCohere."""
    with patch.object(CohereLanguageModel, "_create_http_clients", lambda self: None):
        model = CohereLanguageModel(
            model_name="command-a-03-2025",
            api_key="test-key",
            base_url="https://gateway.internal/cohere",
        )
    with patch("langchain_cohere.ChatCohere") as MockChat:
        model.to_langchain()
    assert MockChat.call_args.kwargs["base_url"] == "https://gateway.internal/cohere"


def test_cohere_to_langchain_omits_default_base_url():
    """The default endpoint is not forwarded (ChatCohere uses its own default)."""
    with patch.object(CohereLanguageModel, "_create_http_clients", lambda self: None):
        model = CohereLanguageModel(model_name="command-a-03-2025", api_key="test-key")
    with patch("langchain_cohere.ChatCohere") as MockChat:
        model.to_langchain()
    assert "base_url" not in MockChat.call_args.kwargs


def test_cohere_to_langchain_warns_when_streaming_is_requested():
    """D-021: streaming is not forwarded on Cohere yet, so say so."""
    with patch.object(CohereLanguageModel, "_create_http_clients", lambda self: None):
        model = CohereLanguageModel(
            model_name="command-a-03-2025", api_key="test-key", streaming=True
        )
    with patch("langchain_cohere.ChatCohere") as MockChat:
        with pytest.warns(UserWarning, match="streaming is not forwarded"):
            model.to_langchain()
    assert "streaming" not in MockChat.call_args.kwargs
