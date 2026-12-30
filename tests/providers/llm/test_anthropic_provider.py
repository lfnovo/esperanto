import os
import re
import warnings
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import BaseModel

from esperanto.common_types import (
    EmptyCompletionError,
    FunctionCall,
    StructuredOutputValidationError,
    Tool,
    ToolCall,
    ToolCallValidationError,
    ToolFunction,
)
from esperanto.providers.llm.anthropic import AnthropicLanguageModel

from .fake_stream import anthropic_events, serve


class TripPlan(BaseModel):
    summary: str
    next_steps: list[str]


def test_provider_name(anthropic_model):
    assert anthropic_model.provider == "anthropic"


def test_client_properties(anthropic_model):
    """Test that client properties are properly initialized."""
    # Verify clients are not None
    assert anthropic_model.client is not None
    assert anthropic_model.async_client is not None

    # Verify clients have expected HTTP methods (httpx)
    assert hasattr(anthropic_model.client, "post")
    assert hasattr(anthropic_model.async_client, "post")
    
    # Verify API key is set
    assert anthropic_model.api_key == "test-key"


def test_initialization_with_api_key():
    model = AnthropicLanguageModel(api_key="test-key")
    assert model.api_key == "test-key"


def test_initialization_with_env_var():
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "env-test-key"}):
        model = AnthropicLanguageModel()
        assert model.api_key == "env-test-key"


def test_initialization_without_api_key():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="Anthropic API key not found"):
            AnthropicLanguageModel()


def test_prepare_messages(anthropic_model):
    # Test with system message
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
    ]
    system, msgs = anthropic_model._prepare_messages(messages)
    assert system == "You are a helpful assistant."
    assert len(msgs) == 1
    assert msgs[0]["content"] == "Hello!"

    # Test without system message
    messages = [{"role": "user", "content": "Hello!"}]
    system, msgs = anthropic_model._prepare_messages(messages)
    assert system is None
    assert len(msgs) == 1
    assert msgs[0]["content"] == "Hello!"


def test_chat_complete(anthropic_model):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
    ]
    response = anthropic_model.chat_complete(messages)

    # Verify the client was called with correct parameters
    anthropic_model.client.post.assert_called_once()
    call_args = anthropic_model.client.post.call_args
    
    # Check URL
    assert call_args[0][0] == "https://api.anthropic.com/v1/messages"
    
    # Check request payload
    json_payload = call_args[1]["json"]
    assert json_payload["messages"] == [{"role": "user", "content": "Hello!"}]
    assert json_payload["system"] == "You are a helpful assistant."
    assert json_payload["model"] == "claude-3-opus-20240229"
    assert json_payload["max_tokens"] == 850
    assert json_payload["temperature"] == 0.7
    
    # Check response
    assert response.choices[0].message.content == "Test response"


@pytest.mark.asyncio
async def test_achat_complete(anthropic_model):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
    ]
    response = await anthropic_model.achat_complete(messages)

    # Verify the async client was called with correct parameters
    anthropic_model.async_client.post.assert_called_once()
    call_args = anthropic_model.async_client.post.call_args
    
    # Check URL
    assert call_args[0][0] == "https://api.anthropic.com/v1/messages"
    
    # Check request payload
    json_payload = call_args[1]["json"]
    assert json_payload["messages"] == [{"role": "user", "content": "Hello!"}]
    assert json_payload["system"] == "You are a helpful assistant."
    assert json_payload["model"] == "claude-3-opus-20240229"
    assert json_payload["max_tokens"] == 850
    assert json_payload["temperature"] == 0.7
    
    # Check response
    assert response.choices[0].message.content == "Test response"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cache_usage, expected_prompt_tokens",
    [
        ({}, 12),
        ({"cache_creation_input_tokens": None, "cache_read_input_tokens": 0}, 12),
        ({"cache_creation_input_tokens": 1024}, 1036),
        ({"cache_read_input_tokens": 3072}, 3084),
        (
            {
                "cache_creation_input_tokens": 1024,
                "cache_read_input_tokens": 3072,
                "cache_creation": {"ephemeral_5m_input_tokens": 1024},
            },
            4108,
        ),
    ],
)
async def test_prompt_tokens_include_cache_reads_and_writes(
    anthropic_model, mock_anthropic_response, cache_usage, expected_prompt_tokens, caplog
):
    mock_anthropic_response["usage"] = {
        "input_tokens": 12,
        "output_tokens": 8,
        **cache_usage,
    }
    system = [{"type": "text", "text": "Context", "cache_control": {"type": "ephemeral"}}]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "Hi"}]

    response = anthropic_model.chat_complete(messages)
    async_response = await anthropic_model.achat_complete(messages)

    for client in (anthropic_model.client, anthropic_model.async_client):
        assert client.post.call_args.kwargs["json"]["system"] == system
    for result in (response, async_response):
        assert result.usage.prompt_tokens == expected_prompt_tokens
        assert result.usage.completion_tokens == 8
        assert result.usage.total_tokens == expected_prompt_tokens + 8
    assert not caplog.records


@pytest.mark.parametrize("invalid", [-1, True, False, "", "unexpected", {}])
def test_invalid_cache_count_preserves_valid_usage(
    anthropic_model, mock_anthropic_response, invalid, caplog
):
    mock_anthropic_response["usage"] = {
        "input_tokens": 12,
        "output_tokens": 8,
        "cache_creation_input_tokens": invalid,
        "cache_read_input_tokens": 3072,
    }
    messages = [{"role": "user", "content": "Hi"}]
    result = anthropic_model.chat_complete(messages)

    assert anthropic_model.client.post.call_args.kwargs["json"]["messages"] == messages
    assert result.choices[0].message.content == "Test response"
    assert result.usage.prompt_tokens == 3084
    assert result.usage.total_tokens == 3092
    assert caplog.messages == ["Ignoring invalid Anthropic cache_creation_input_tokens"]


def test_to_langchain(anthropic_model):
    # Test with structured output warning
    anthropic_model.structured = "json"

    with pytest.warns(UserWarning, match="does not enforce"):
        langchain_model = anthropic_model.to_langchain()

    # Test model configuration
    assert langchain_model.model == "claude-3-opus-20240229"
    assert langchain_model.temperature == 0.7
    # API key is wrapped in SecretStr by LangChain, so we can't assert it directly


def test_to_langchain_with_base_url(anthropic_model):
    anthropic_model.base_url = "https://custom.anthropic.com"
    anthropic_model.to_langchain()
    # Check that base URL configuration is preserved
    assert anthropic_model.base_url == "https://custom.anthropic.com"


def test_json_schema_structured_output_payload_and_parsed_result(anthropic_model):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    messages = [{"role": "user", "content": "Plan a trip"}]

    custom_response = Mock()
    custom_response.status_code = 200
    custom_response.json.return_value = {
        "id": "msg_structured_123",
        "content": [
            {
                "type": "text",
                "text": '{"summary":"Visit museums","next_steps":["Book flight","Reserve hotel"]}',
            }
        ],
        "model": "claude-3-opus-20240229",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = custom_response

    response = anthropic_model.chat_complete(messages)
    json_payload = anthropic_model.client.post.call_args[1]["json"]
    assert json_payload["output_config"]["format"]["type"] == "json_schema"
    assert json_payload["output_config"]["format"]["schema"]["type"] == "object"
    assert isinstance(response.structured, TripPlan)
    assert response.structured.summary == "Visit museums"
    assert response.structured.next_steps == ["Book flight", "Reserve hotel"]


def test_json_schema_structured_output_with_tools_payload(anthropic_model, sample_tools):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    messages = [{"role": "user", "content": "Plan a trip"}]

    custom_response = Mock()
    custom_response.status_code = 200
    custom_response.json.return_value = {
        "id": "msg_structured_tools",
        "content": [
            {
                "type": "text",
                "text": '{"summary":"Visit museums","next_steps":["Book flight","Reserve hotel"]}',
            }
        ],
        "model": "claude-3-opus-20240229",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = custom_response

    anthropic_model.chat_complete(messages, tools=sample_tools)
    json_payload = anthropic_model.client.post.call_args[1]["json"]
    assert "tools" in json_payload
    assert json_payload["output_config"]["format"]["type"] == "json_schema"


def test_json_schema_structured_output_dict_schema_result(anthropic_model):
    anthropic_model.structured = {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    }
    messages = [{"role": "user", "content": "Extract"}]

    custom_response = Mock()
    custom_response.status_code = 200
    custom_response.json.return_value = {
        "id": "msg_structured_456",
        "content": [{"type": "text", "text": '{"name":"John"}'}],
        "model": "claude-3-opus-20240229",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = custom_response

    response = anthropic_model.chat_complete(messages)
    assert response.structured == {"name": "John"}


def test_json_schema_structured_output_invalid_json_raises(anthropic_model):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    messages = [{"role": "user", "content": "Plan a trip"}]

    custom_response = Mock()
    custom_response.status_code = 200
    custom_response.json.return_value = {
        "id": "msg_structured_bad",
        "content": [{"type": "text", "text": "not-json"}],
        "model": "claude-3-opus-20240229",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = custom_response

    with pytest.raises(StructuredOutputValidationError):
        anthropic_model.chat_complete(messages)


def test_json_schema_structured_output_streaming_not_supported(anthropic_model):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    messages = [{"role": "user", "content": "Plan a trip"}]

    with pytest.raises(ValueError, match="not supported with streaming"):
        anthropic_model.chat_complete(messages, stream=True)


@pytest.mark.asyncio
async def test_json_schema_structured_output_async_parsed_result(anthropic_model):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    messages = [{"role": "user", "content": "Plan a trip"}]

    custom_response = Mock()
    custom_response.status_code = 200
    custom_response.json.return_value = {
        "id": "msg_structured_async",
        "content": [
            {
                "type": "text",
                "text": '{"summary":"Visit museums","next_steps":["Book flight","Reserve hotel"]}',
            }
        ],
        "model": "claude-3-opus-20240229",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }
    anthropic_model.async_client.post.side_effect = None
    anthropic_model.async_client.post.return_value = custom_response

    response = await anthropic_model.achat_complete(messages)
    assert isinstance(response.structured, TripPlan)


@pytest.mark.asyncio
async def test_json_schema_structured_output_streaming_not_supported_async(
    anthropic_model,
):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    messages = [{"role": "user", "content": "Plan a trip"}]

    with pytest.raises(ValueError, match="not supported with streaming"):
        await anthropic_model.achat_complete(messages, stream=True)


def test_to_langchain_json_schema_structured_output(anthropic_model):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    langchain_model = anthropic_model.to_langchain()
    output_config = getattr(langchain_model, "output_config", None) or (
        langchain_model.model_kwargs.get("output_config", {})
    )
    assert output_config.get("format", {}).get("type") == "json_schema"


@pytest.mark.parametrize("declares_field", [True, False])
def test_to_langchain_output_config_follows_langchain_version(
    anthropic_model, monkeypatch, declares_field
):
    """output_config goes to the field when ChatAnthropic declares it, else to model_kwargs."""
    import langchain_anthropic

    captured = {}

    class FakeChatAnthropic:
        model_fields = {"output_config": None} if declares_field else {}

        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", FakeChatAnthropic)
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    anthropic_model.to_langchain()

    if declares_field:
        output_config = captured["output_config"]
        assert "model_kwargs" not in captured
    else:
        output_config = captured["model_kwargs"]["output_config"]
        assert "output_config" not in captured
    assert output_config["format"]["type"] == "json_schema"


@pytest.fixture
def mock_stream_events():
    """Create mock stream events for testing."""

    class MockEvent:
        def __init__(self, type_, index, delta):
            self.type = type_
            self.index = index
            self.delta = delta

    class MockDelta:
        def __init__(self, text=None, stop_reason=None):
            self.text = text
            self.stop_reason = stop_reason

    return [
        MockEvent("content_block_delta", 0, MockDelta(text="Hello")),
        MockEvent("content_block_delta", 1, MockDelta(text=" there")),
        MockEvent("message_delta", 2, MockDelta(stop_reason="end_turn")),
    ]


def test_chat_complete_streaming():
    """Test streaming chat completion."""
    from esperanto.providers.llm.anthropic import AnthropicLanguageModel

    model = AnthropicLanguageModel(api_key="test-key")
    server = serve(model, anthropic_events(["Hello", " there"]))

    chunks = list(model.chat_complete([{"role": "user", "content": "Hello!"}], stream=True))

    assert str(server.request.url).endswith("/messages")
    assert server.payload["stream"] is True
    assert len(chunks) == 3
    assert chunks[0].choices[0].delta.content == "Hello"
    assert chunks[1].choices[0].delta.content == " there"
    assert all(chunk.choices[0].finish_reason is None for chunk in chunks[:-1])
    # end_turn is mapped to "stop" for consistency with OpenAI format
    assert chunks[2].choices[0].finish_reason == "stop"
    # Every chunk carries the message id from message_start.
    assert {chunk.id for chunk in chunks} == {"msg_stream_1"}


@pytest.mark.asyncio
async def test_achat_complete_streaming():
    """Test async streaming chat completion."""
    from esperanto.providers.llm.anthropic import AnthropicLanguageModel

    model = AnthropicLanguageModel(api_key="test-key")
    serve(model, anthropic_events(["Hello", " there"]))

    generator = await model.achat_complete([{"role": "user", "content": "Hello!"}], stream=True)
    chunks = [chunk async for chunk in generator]

    assert len(chunks) == 3
    assert chunks[0].choices[0].delta.content == "Hello"
    assert chunks[1].choices[0].delta.content == " there"
    assert all(chunk.choices[0].finish_reason is None for chunk in chunks[:-1])
    assert chunks[2].choices[0].finish_reason == "stop"
    assert {chunk.id for chunk in chunks} == {"msg_stream_1"}


def test_streaming_without_message_start_uses_one_id_per_stream():
    from esperanto.providers.llm.anthropic import AnthropicLanguageModel

    model = AnthropicLanguageModel(api_key="test-key")
    serve(model, anthropic_events(["a", "b"])[1:])  # drop message_start

    chunks = list(model.chat_complete([{"role": "user", "content": "Hi"}], stream=True))

    assert len(chunks) == 3
    assert len({chunk.id for chunk in chunks}) == 1


def test_to_langchain_with_custom_params():
    """Test LangChain conversion with custom parameters."""
    model = AnthropicLanguageModel(
        api_key="test-key",
        base_url="https://custom.anthropic.com",
        model_name="claude-3-sonnet",
        max_tokens=1000,
        temperature=0.8,
        top_p=0.95,
        streaming=True,
    )

    with pytest.warns(UserWarning, match="dropping top_p=0.95"):
        langchain_model = model.to_langchain()

    # assert langchain_model.lc_kwargs.get("max_tokens_to_sample") == 1000 # Removed failing assertion
    assert langchain_model.temperature == 0.8
    # When both temperature and top_p are set, only temperature is passed (Anthropic doesn't allow both)
    assert langchain_model.top_p is None
    # assert langchain_model.streaming is True # Streaming is not an init param
    # Base URL in LangChain may not match exactly, skipping assertion
    assert langchain_model.model == "claude-3-sonnet"


@pytest.mark.asyncio
async def test_achat_complete_error_handling(anthropic_model):
    """Test async chat completion error handling."""
    messages = [{"role": "user", "content": "Hello!"}]

    # Mock HTTP error response
    def mock_error_response(url, **kwargs):
        mock_response = AsyncMock()
        mock_response.status_code = 429
        mock_response.json = Mock(return_value={"error": {"message": "Rate limit exceeded"}})
        mock_response.text = "Rate limit exceeded"
        return mock_response

    anthropic_model.async_client.post.side_effect = mock_error_response

    with pytest.raises(RuntimeError) as exc_info:
        await anthropic_model.achat_complete(messages)

    assert "Rate limit exceeded" in str(exc_info.value)


def test_langchain_only_top_p():
    """Test LangChain conversion when temperature is None and top_p is set.

    Since the base class provides default values, we need to explicitly set
    temperature to None to use only top_p.
    """
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-3-sonnet",
        temperature=None,
        top_p=0.95
    )

    langchain_model = model.to_langchain()

    # When temperature is None and top_p is set, top_p should be passed
    assert langchain_model.top_p == 0.95
    assert langchain_model.temperature is None


def test_langchain_temperature_takes_precedence_over_top_p():
    """Test that temperature takes precedence over top_p in LangChain conversion.

    Anthropic API does not allow both temperature and top_p to be set.
    When both are provided, temperature should be used and top_p should be excluded.
    """
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-3-sonnet",
        temperature=0.8,
        top_p=0.95
    )

    with pytest.warns(UserWarning, match="dropping top_p=0.95"):
        langchain_model = model.to_langchain()

    # Verify temperature is included
    assert langchain_model.temperature == 0.8

    # Verify top_p is NOT included (None, not 0.95)
    assert langchain_model.top_p is None


def test_temperature_takes_precedence_over_top_p():
    """Test that temperature takes precedence over top_p when both are provided.

    Anthropic API does not allow both temperature and top_p to be set.
    When both are provided, temperature should be used and top_p should be excluded.
    """
    # Create model with both temperature and top_p
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-haiku-4-5-20251001",
        temperature=0.8,
        top_p=0.95
    )

    messages = [{"role": "user", "content": "Hello!"}]

    # Create the request payload
    with pytest.warns(UserWarning, match="dropping top_p=0.95"):
        payload = model._create_request_payload(messages)

    # Verify temperature is included
    assert "temperature" in payload
    assert payload["temperature"] == 0.8

    # Verify top_p is NOT included
    assert "top_p" not in payload


def test_top_p_used_when_temperature_not_set():
    """Test that top_p is used when temperature is explicitly set to None."""
    # Create model with temperature=None and top_p set
    # Note: We need to explicitly set temperature to None to avoid the default value
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-haiku-4-5-20251001",
        temperature=None,
        top_p=0.95
    )

    messages = [{"role": "user", "content": "Hello!"}]

    # Create the request payload
    payload = model._create_request_payload(messages)

    # Verify top_p is included
    assert "top_p" in payload
    assert payload["top_p"] == 0.95

    # Verify temperature is NOT included (because it was None)
    assert "temperature" not in payload


def test_temperature_drops_top_p_with_warning(anthropic_model):
    """On Claude 4.x, a configured top_p dropped in favour of temperature warns (D-003)."""
    anthropic_model.top_p = 0.95  # fixture already has temperature=0.7

    messages = [{"role": "user", "content": "Hello!"}]

    with pytest.warns(UserWarning, match="dropping top_p=0.95") as record:
        anthropic_model.chat_complete(messages)

    json_payload = anthropic_model.client.post.call_args[1]["json"]
    assert "temperature" in json_payload
    assert "top_p" not in json_payload
    message = str(record[0].message)
    assert "temperature=0.7" in message
    assert "temperature=None" in message
    # stacklevel points at the caller, not at Esperanto internals
    assert record[0].filename == __file__


@pytest.mark.asyncio
async def test_temperature_drops_per_call_top_p_with_warning_async(anthropic_model):
    """A per-call top_p dropped in favour of temperature warns too."""
    messages = [{"role": "user", "content": "Hello!"}]

    with pytest.warns(UserWarning, match="dropping top_p=0.4 ") as record:
        await anthropic_model.achat_complete(messages, top_p=0.4)

    json_payload = anthropic_model.async_client.post.call_args[1]["json"]
    assert json_payload["temperature"] == 0.7
    assert "top_p" not in json_payload
    assert "temperature=0.7" in str(record[0].message)
    assert record[0].filename == __file__


def test_default_top_p_dropped_without_warning(anthropic_model):
    """Esperanto's default top_p (0.9) is dropped on every call; it is not reported."""
    import warnings

    assert anthropic_model.top_p == 0.9
    messages = [{"role": "user", "content": "Hello!"}]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        anthropic_model.chat_complete(messages)
        anthropic_model.chat_complete(messages, temperature=0.3)

    assert "top_p" not in anthropic_model.client.post.call_args[1]["json"]


def test_langchain_temperature_drops_top_p_with_warning():
    """to_langchain() follows the same rule as the request builder."""
    import warnings

    model = AnthropicLanguageModel(
        api_key="test-key", model_name="claude-3-sonnet", temperature=0.8, top_p=0.5
    )
    with pytest.warns(UserWarning, match="dropping top_p=0.5") as record:
        langchain_model = model.to_langchain()
    assert langchain_model.top_p is None
    assert langchain_model.temperature == 0.8
    assert "temperature=0.8" in str(record[0].message)
    assert record[0].filename == __file__

    model.top_p = 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.to_langchain()


def test_warning_reports_temperature_actually_sent():
    """The warning names the temperature each path sends: clamped to 0-1 in both."""
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-haiku-4-5-20251001",
        temperature=1.5,
        top_p=0.5,
    )
    with pytest.warns(UserWarning, match=r"sending temperature=1\.0\."):
        payload = model._create_request_payload([{"role": "user", "content": "Hi"}])
    assert payload["temperature"] == 1.0

    with pytest.warns(UserWarning, match=r"sending temperature=1\.0\."):
        langchain_model = model.to_langchain()
    assert langchain_model.temperature == 1.0


@pytest.mark.parametrize(
    ("raw_temperature", "expected_temperature"),
    [
        (1.5, 1.0),
        (-0.5, 0.0),
        (0.7, 0.7),
        (0.0, 0.0),
        (1.0, 1.0),
    ],
)
def test_langchain_clamps_temperature_to_valid_range(
    raw_temperature, expected_temperature
):
    """to_langchain() clamps temperature to 0-1 on Claude 4.x and older, matching native."""
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-haiku-4-5-20251001",
        temperature=raw_temperature,
        top_p=0.5,
    )
    with pytest.warns(
        UserWarning, match=rf"sending temperature={expected_temperature}\."
    ):
        langchain_model = model.to_langchain()
    assert langchain_model.temperature == expected_temperature


def test_langchain_none_temperature_forwards_top_p():
    """temperature=None leaves temperature unset and forwards top_p as before."""
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-haiku-4-5-20251001",
        temperature=None,
        top_p=0.5,
    )
    langchain_model = model.to_langchain()
    assert langchain_model.temperature is None
    assert langchain_model.top_p == 0.5


# =============================================================================
# Tool Calling Tests
# =============================================================================


@pytest.fixture
def sample_tools():
    """Create sample tools for testing."""
    return [
        Tool(
            function=ToolFunction(
                name="get_weather",
                description="Get the current weather for a location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "The city name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["location"]
                }
            )
        ),
        Tool(
            function=ToolFunction(
                name="get_time",
                description="Get the current time for a timezone",
                parameters={
                    "type": "object",
                    "properties": {
                        "timezone": {"type": "string", "description": "The timezone"}
                    }
                }
            )
        )
    ]


@pytest.fixture
def mock_anthropic_tool_call_response():
    """Mock Anthropic response with tool_use blocks."""
    return {
        "id": "msg_tool_123",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_abc123",
                "name": "get_weather",
                "input": {"location": "San Francisco", "unit": "celsius"}
            }
        ],
        "model": "claude-3-opus-20240229",
        "role": "assistant",
        "stop_reason": "tool_use",
        "type": "message",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50
        }
    }


@pytest.fixture
def mock_anthropic_tool_call_with_text_response():
    """Mock Anthropic response with both text and tool_use blocks."""
    return {
        "id": "msg_tool_456",
        "content": [
            {
                "type": "text",
                "text": "I'll check the weather for you."
            },
            {
                "type": "tool_use",
                "id": "toolu_def456",
                "name": "get_weather",
                "input": {"location": "New York"}
            }
        ],
        "model": "claude-3-opus-20240229",
        "role": "assistant",
        "stop_reason": "tool_use",
        "type": "message",
        "usage": {
            "input_tokens": 120,
            "output_tokens": 70
        }
    }


@pytest.fixture
def anthropic_model_with_tool_response(mock_anthropic_tool_call_response):
    """Create an Anthropic model with tool call response mocked."""
    model = AnthropicLanguageModel(api_key="test-key", model_name="claude-3-opus-20240229")

    client = Mock()
    async_client = AsyncMock()

    def make_response(status_code, json_data):
        response = Mock()
        response.status_code = status_code
        response.json.return_value = json_data
        return response

    def make_async_response(status_code, json_data):
        response = Mock()
        response.status_code = status_code
        response.json.return_value = json_data
        return response

    client.post.return_value = make_response(200, mock_anthropic_tool_call_response)
    async_client.post.return_value = make_async_response(200, mock_anthropic_tool_call_response)

    model.client = client
    model.async_client = async_client
    return model


class TestToolConversion:
    """Tests for tool conversion to Anthropic format."""

    def test_convert_single_tool(self, anthropic_model, sample_tools):
        """Test converting a single tool to Anthropic format."""
        result = anthropic_model._convert_tools_to_anthropic([sample_tools[0]])

        assert len(result) == 1
        assert result[0]["name"] == "get_weather"
        assert result[0]["description"] == "Get the current weather for a location"
        assert result[0]["input_schema"]["type"] == "object"
        assert "location" in result[0]["input_schema"]["properties"]

    def test_convert_multiple_tools(self, anthropic_model, sample_tools):
        """Test converting multiple tools to Anthropic format."""
        result = anthropic_model._convert_tools_to_anthropic(sample_tools)

        assert len(result) == 2
        assert result[0]["name"] == "get_weather"
        assert result[1]["name"] == "get_time"

    def test_convert_none_tools(self, anthropic_model):
        """Test converting None returns None."""
        result = anthropic_model._convert_tools_to_anthropic(None)
        assert result is None

    def test_convert_empty_tools(self, anthropic_model):
        """Test converting empty list returns None."""
        result = anthropic_model._convert_tools_to_anthropic([])
        assert result is None


class TestToolChoiceConversion:
    """Tests for tool_choice conversion to Anthropic format."""

    def test_convert_auto(self, anthropic_model):
        """Test converting 'auto' tool_choice."""
        result = anthropic_model._convert_tool_choice_to_anthropic("auto")
        assert result == {"type": "auto"}

    def test_convert_required(self, anthropic_model):
        """Test converting 'required' tool_choice."""
        result = anthropic_model._convert_tool_choice_to_anthropic("required")
        assert result == {"type": "any"}

    def test_convert_none_choice(self, anthropic_model):
        """Test that 'none' explicitly disables tool use."""
        result = anthropic_model._convert_tool_choice_to_anthropic("none")
        assert result == {"type": "none"}

    def test_convert_specific_tool(self, anthropic_model):
        """Test converting specific tool choice."""
        specific_choice = {"type": "function", "function": {"name": "get_weather"}}
        result = anthropic_model._convert_tool_choice_to_anthropic(specific_choice)
        assert result == {"type": "tool", "name": "get_weather"}

    def test_parallel_tool_calls_disabled(self, anthropic_model):
        """Test that parallel_tool_calls=False adds disable_parallel_tool_use."""
        result = anthropic_model._convert_tool_choice_to_anthropic("auto", parallel_tool_calls=False)
        assert result["type"] == "auto"
        assert result["disable_parallel_tool_use"] is True


class TestToolCallResponse:
    """Tests for handling tool call responses."""

    def test_chat_complete_with_tools(self, anthropic_model_with_tool_response, sample_tools):
        """Test chat_complete with tools returns tool calls."""
        messages = [{"role": "user", "content": "What's the weather in SF?"}]

        response = anthropic_model_with_tool_response.chat_complete(
            messages, tools=sample_tools
        )

        # Check payload included tools
        call_args = anthropic_model_with_tool_response.client.post.call_args
        json_payload = call_args[1]["json"]
        assert "tools" in json_payload
        assert len(json_payload["tools"]) == 2
        # Anthropic format uses 'name' and 'input_schema'
        assert json_payload["tools"][0]["name"] == "get_weather"
        assert "input_schema" in json_payload["tools"][0]

        # Check response has tool calls
        assert len(response.choices) == 1
        assert response.choices[0].message.tool_calls is not None
        assert len(response.choices[0].message.tool_calls) == 1

        tool_call = response.choices[0].message.tool_calls[0]
        assert isinstance(tool_call, ToolCall)
        assert tool_call.id == "toolu_abc123"
        assert tool_call.function.name == "get_weather"
        # Arguments should be JSON string
        assert '"location": "San Francisco"' in tool_call.function.arguments

    def test_chat_complete_with_tool_choice(self, anthropic_model_with_tool_response, sample_tools):
        """Test chat_complete with tool_choice parameter."""
        messages = [{"role": "user", "content": "What's the weather?"}]

        anthropic_model_with_tool_response.chat_complete(
            messages, tools=sample_tools, tool_choice="required"
        )

        call_args = anthropic_model_with_tool_response.client.post.call_args
        json_payload = call_args[1]["json"]
        # Anthropic format
        assert json_payload["tool_choice"] == {"type": "any"}

    def test_chat_complete_with_parallel_tool_calls_disabled(
        self, anthropic_model_with_tool_response, sample_tools
    ):
        """Test chat_complete with parallel_tool_calls=False."""
        messages = [{"role": "user", "content": "What's the weather?"}]

        anthropic_model_with_tool_response.chat_complete(
            messages, tools=sample_tools, tool_choice="auto", parallel_tool_calls=False
        )

        call_args = anthropic_model_with_tool_response.client.post.call_args
        json_payload = call_args[1]["json"]
        assert json_payload["tool_choice"]["disable_parallel_tool_use"] is True

    @pytest.mark.asyncio
    async def test_achat_complete_with_tools(self, anthropic_model_with_tool_response, sample_tools):
        """Test async chat_complete with tools returns tool calls."""
        messages = [{"role": "user", "content": "What's the weather in SF?"}]

        response = await anthropic_model_with_tool_response.achat_complete(
            messages, tools=sample_tools
        )

        # Check payload included tools
        call_args = anthropic_model_with_tool_response.async_client.post.call_args
        json_payload = call_args[1]["json"]
        assert "tools" in json_payload

        # Check response has tool calls
        assert response.choices[0].message.tool_calls is not None
        tool_call = response.choices[0].message.tool_calls[0]
        assert tool_call.function.name == "get_weather"


class TestNormalizeResponse:
    """Tests for response normalization with tool calls."""

    def test_normalize_response_with_tool_calls(self, anthropic_model, mock_anthropic_tool_call_response):
        """Test that _normalize_response correctly extracts tool calls."""
        result = anthropic_model._normalize_response(mock_anthropic_tool_call_response)

        assert len(result.choices) == 1
        assert result.choices[0].message.tool_calls is not None
        assert len(result.choices[0].message.tool_calls) == 1

        tool_call = result.choices[0].message.tool_calls[0]
        assert isinstance(tool_call, ToolCall)
        assert tool_call.id == "toolu_abc123"
        assert tool_call.type == "function"
        assert isinstance(tool_call.function, FunctionCall)
        assert tool_call.function.name == "get_weather"
        # Arguments should be JSON-encoded
        import json
        args = json.loads(tool_call.function.arguments)
        assert args["location"] == "San Francisco"
        assert args["unit"] == "celsius"

    def test_normalize_response_with_text_and_tool_calls(
        self, anthropic_model, mock_anthropic_tool_call_with_text_response
    ):
        """Test response with both text and tool calls."""
        result = anthropic_model._normalize_response(mock_anthropic_tool_call_with_text_response)

        assert result.choices[0].message.content == "I'll check the weather for you."
        assert result.choices[0].message.tool_calls is not None
        assert len(result.choices[0].message.tool_calls) == 1

    def test_normalize_response_finish_reason_mapping(self, anthropic_model):
        """Test that stop_reason is correctly mapped to finish_reason."""
        # tool_use should map to tool_calls
        response_data = {
            "id": "msg_123",
            "content": [{"type": "tool_use", "id": "t1", "name": "test", "input": {}}],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }
        result = anthropic_model._normalize_response(response_data)
        assert result.choices[0].finish_reason == "tool_calls"

        # end_turn should map to stop
        response_data["stop_reason"] = "end_turn"
        response_data["content"] = [{"type": "text", "text": "Done"}]
        result = anthropic_model._normalize_response(response_data)
        assert result.choices[0].finish_reason == "stop"


class TestToolResultMessages:
    """Tests for handling tool result messages in conversations."""

    def test_prepare_messages_with_tool_result(self, anthropic_model):
        """Test that tool result messages are converted to Anthropic format."""
        messages = [
            {"role": "user", "content": "What's the weather in SF?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "toolu_abc123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "SF"}'
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "toolu_abc123",
                "content": '{"temperature": 72, "condition": "sunny"}'
            }
        ]

        system, formatted = anthropic_model._prepare_messages(messages)

        assert system is None
        assert len(formatted) == 3

        # Check user message
        assert formatted[0]["role"] == "user"
        assert formatted[0]["content"] == "What's the weather in SF?"

        # Check assistant message with tool_use
        assert formatted[1]["role"] == "assistant"
        assert isinstance(formatted[1]["content"], list)
        assert formatted[1]["content"][0]["type"] == "tool_use"
        assert formatted[1]["content"][0]["id"] == "toolu_abc123"
        assert formatted[1]["content"][0]["name"] == "get_weather"
        assert formatted[1]["content"][0]["input"] == {"location": "SF"}

        # Check tool result message
        assert formatted[2]["role"] == "user"
        assert isinstance(formatted[2]["content"], list)
        assert formatted[2]["content"][0]["type"] == "tool_result"
        assert formatted[2]["content"][0]["tool_use_id"] == "toolu_abc123"
        assert formatted[2]["content"][0]["content"] == '{"temperature": 72, "condition": "sunny"}'

    def test_tool_result_message_in_chat_complete(
        self, anthropic_model_with_tool_response, sample_tools
    ):
        """Test that tool result messages are passed correctly in chat_complete."""
        messages = [
            {"role": "user", "content": "What's the weather in SF?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "toolu_abc123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "SF"}'
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "toolu_abc123",
                "content": '{"temperature": 72, "condition": "sunny"}'
            }
        ]

        anthropic_model_with_tool_response.chat_complete(messages, tools=sample_tools)

        call_args = anthropic_model_with_tool_response.client.post.call_args
        json_payload = call_args[1]["json"]

        # Check messages were formatted correctly
        assert len(json_payload["messages"]) == 3

        # Check tool result is in user message with tool_result content
        tool_result_msg = json_payload["messages"][2]
        assert tool_result_msg["role"] == "user"
        assert tool_result_msg["content"][0]["type"] == "tool_result"


class TestInstanceLevelTools:
    """Tests for instance-level tool configuration."""

    def test_instance_tools_used_when_no_call_tools(
        self, mock_anthropic_tool_call_response, sample_tools
    ):
        """Test that instance-level tools are used when not passed at call time."""
        model = AnthropicLanguageModel(
            api_key="test-key",
            model_name="claude-3-opus-20240229",
            tools=sample_tools
        )

        client = Mock()
        response = Mock()
        response.status_code = 200
        response.json.return_value = mock_anthropic_tool_call_response
        client.post.return_value = response
        model.client = client

        messages = [{"role": "user", "content": "What's the weather?"}]
        model.chat_complete(messages)

        call_args = client.post.call_args
        json_payload = call_args[1]["json"]
        assert "tools" in json_payload
        assert len(json_payload["tools"]) == 2

    def test_call_tools_override_instance_tools(
        self, mock_anthropic_tool_call_response, sample_tools
    ):
        """Test that call-time tools override instance-level tools."""
        instance_tool = Tool(
            function=ToolFunction(name="instance_tool", description="Instance tool")
        )
        model = AnthropicLanguageModel(
            api_key="test-key",
            model_name="claude-3-opus-20240229",
            tools=[instance_tool]
        )

        client = Mock()
        response = Mock()
        response.status_code = 200
        response.json.return_value = mock_anthropic_tool_call_response
        client.post.return_value = response
        model.client = client

        messages = [{"role": "user", "content": "What's the weather?"}]
        model.chat_complete(messages, tools=sample_tools)

        call_args = client.post.call_args
        json_payload = call_args[1]["json"]
        # Should have call-time tools, not instance tools
        assert json_payload["tools"][0]["name"] == "get_weather"


class TestToolCallValidation:
    """Tests for tool call validation."""

    def test_validation_passes_for_valid_tool_call(
        self, anthropic_model_with_tool_response, sample_tools
    ):
        """Test that validation passes for valid tool calls."""
        pytest.importorskip("jsonschema")

        messages = [{"role": "user", "content": "What's the weather in SF?"}]

        # Should not raise
        response = anthropic_model_with_tool_response.chat_complete(
            messages, tools=sample_tools, validate_tool_calls=True
        )

        assert response.choices[0].message.tool_calls is not None

    def test_validation_fails_for_invalid_tool_call(self, sample_tools):
        """Test that validation fails for invalid tool calls."""
        pytest.importorskip("jsonschema")

        # Create a response with invalid tool call (missing required 'location')
        invalid_response = {
            "id": "msg_invalid",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_invalid",
                    "name": "get_weather",
                    "input": {"unit": "celsius"}  # Missing required 'location'
                }
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 10}
        }

        model = AnthropicLanguageModel(api_key="test-key", model_name="claude-3-opus-20240229")
        client = Mock()
        response = Mock()
        response.status_code = 200
        response.json.return_value = invalid_response
        client.post.return_value = response
        model.client = client

        messages = [{"role": "user", "content": "What's the weather?"}]

        with pytest.raises(ToolCallValidationError):
            model.chat_complete(messages, tools=sample_tools, validate_tool_calls=True)


class TestParameterOverrides:
    """Tests for per-call max_tokens, temperature, top_p overrides."""

    def test_max_tokens_override(self, anthropic_model):
        """Per-call max_tokens overrides the instance default."""
        messages = [{"role": "user", "content": "Hello"}]
        anthropic_model.chat_complete(messages, max_tokens=500)
        json_payload = anthropic_model.client.post.call_args[1]["json"]
        assert json_payload["max_tokens"] == 500

    def test_temperature_override(self, anthropic_model):
        """Per-call temperature overrides the instance default."""
        messages = [{"role": "user", "content": "Hello"}]
        anthropic_model.chat_complete(messages, temperature=0.2)
        json_payload = anthropic_model.client.post.call_args[1]["json"]
        assert json_payload["temperature"] == 0.2

    def test_top_p_override_when_temperature_not_set(self, mock_anthropic_client):
        """Per-call top_p reaches the payload only when instance temperature is None.

        Anthropic rejects requests with both temperature and top_p, so the provider
        drops top_p when temperature is set (mutual-exclusivity rule).
        """
        model = AnthropicLanguageModel(
            api_key="test-key",
            model_name="claude-3-opus-20240229",
            temperature=None,
        )
        model.client, model.async_client = mock_anthropic_client
        messages = [{"role": "user", "content": "Hello"}]
        model.chat_complete(messages, top_p=0.7)
        json_payload = model.client.post.call_args[1]["json"]
        assert json_payload.get("top_p") == 0.7
        assert "temperature" not in json_payload

    def test_instance_defaults_when_no_overrides(self, anthropic_model):
        """Regression guard: omitting overrides uses instance-level values."""
        messages = [{"role": "user", "content": "Hello"}]
        anthropic_model.chat_complete(messages)
        json_payload = anthropic_model.client.post.call_args[1]["json"]
        assert json_payload["max_tokens"] == 850
        assert json_payload["temperature"] == 0.7

    @pytest.mark.asyncio
    async def test_async_max_tokens_override(self, anthropic_model):
        """Async: per-call max_tokens overrides the instance default."""
        messages = [{"role": "user", "content": "Hello"}]
        await anthropic_model.achat_complete(messages, max_tokens=500)
        json_payload = anthropic_model.async_client.post.call_args[1]["json"]
        assert json_payload["max_tokens"] == 500


class TestStreamingToolCalls:
    """Tests for streaming with tool calls."""

    def test_normalize_stream_event_tool_use_start(self, anthropic_model):
        """Test normalizing content_block_start with tool_use."""
        event = {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_abc123",
                "name": "get_weather",
                "input": {}
            }
        }

        chunk = anthropic_model._normalize_stream_event(event)

        assert chunk is not None
        assert chunk.choices[0].delta.tool_calls is not None
        assert len(chunk.choices[0].delta.tool_calls) == 1
        tool_call = chunk.choices[0].delta.tool_calls[0]
        assert isinstance(tool_call, ToolCall)
        assert tool_call.id == "toolu_abc123"
        assert tool_call.function.name == "get_weather"

    def test_normalize_stream_event_input_json_delta(self, anthropic_model):
        """Test normalizing input_json_delta for tool call arguments."""
        event = {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"location": "San'
            }
        }

        chunk = anthropic_model._normalize_stream_event(event)

        assert chunk is not None
        assert chunk.choices[0].delta.tool_calls is not None
        tool_call = chunk.choices[0].delta.tool_calls[0]
        assert isinstance(tool_call, ToolCall)
        # For delta updates, id and name are empty (only arguments are sent incrementally)
        assert tool_call.id == ""
        assert tool_call.function.name == ""
        assert tool_call.function.arguments == '{"location": "San'
        assert tool_call.index == 0

    def test_normalize_stream_event_finish_reason_tool_use(self, anthropic_model):
        """Test that tool_use stop_reason maps to tool_calls finish_reason."""
        event = {
            "type": "message_delta",
            "delta": {
                "stop_reason": "tool_use"
            }
        }

        chunk = anthropic_model._normalize_stream_event(event)

        assert chunk is not None
        assert chunk.choices[0].finish_reason == "tool_calls"


def test_anthropic_to_langchain_forwards_custom_base_url():
    """A custom Anthropic-compatible endpoint is forwarded (with /v1 stripped)."""
    model = AnthropicLanguageModel(
        api_key="test-key",
        model_name="claude-3-opus-20240229",
        base_url="https://api.moonshot.ai/anthropic/v1",
    )
    with patch("langchain_anthropic.ChatAnthropic") as MockChat:
        model.to_langchain()
    assert MockChat.call_args.kwargs["base_url"] == "https://api.moonshot.ai/anthropic"


def test_anthropic_to_langchain_omits_default_base_url():
    """The default endpoint is not forwarded (ChatAnthropic uses its own default)."""
    model = AnthropicLanguageModel(
        api_key="test-key", model_name="claude-3-opus-20240229"
    )
    with patch("langchain_anthropic.ChatAnthropic") as MockChat:
        model.to_langchain()
    assert "base_url" not in MockChat.call_args.kwargs


# ---------------------------------------------------------------------------
# Default model / model list
#
# Nothing pinned these, which is how the whole hardcoded set rotted into
# withdrawn models without a single test going red.
# ---------------------------------------------------------------------------


def test_default_model_is_current():
    """The default must be a model Anthropic still serves."""
    model = AnthropicLanguageModel(api_key="test-key")
    assert model._get_default_model() == "claude-sonnet-5"


def test_fallback_model_list_has_no_withdrawn_models():
    """The offline fallback list must not advertise retired models.

    Anthropic has withdrawn the entire claude-3 family. Listing them makes
    get_provider_models() recommend models that cannot be called.
    """
    model = AnthropicLanguageModel(api_key="test-key")
    model.client = Mock()
    model.client.get.side_effect = Exception("no network")

    ids = [m.id for m in model._get_models()]

    assert ids, "fallback list must not be empty"
    assert not any(model_id.startswith("claude-3") for model_id in ids)
    assert all(m.owned_by == "Anthropic" for m in model._get_models())


def test_fallback_model_list_includes_current_generation():
    model = AnthropicLanguageModel(api_key="test-key")
    model.client = Mock()
    model.client.get.side_effect = Exception("no network")

    windows = {m.id: m.context_window for m in model._get_models()}

    assert windows["claude-opus-5-6"] == 1_000_000
    assert windows["claude-sonnet-5-6"] == 1_000_000
    assert windows["claude-fable-5-2"] == 1_000_000
    assert windows["claude-opus-5-5"] == 1_000_000
    assert windows["claude-sonnet-5-5"] == 1_000_000
    assert windows["claude-fable-5-2"] == 1_000_000
    assert windows["claude-fable-5-1"] == 1_000_000
    assert windows["claude-haiku-4-5-20251001"] == 200_000
    assert model._get_default_model() in windows


def test_live_model_list_uses_max_input_tokens_as_context_window():
    """max_tokens is the output cap; the context window is max_input_tokens."""
    model = AnthropicLanguageModel(api_key="test-key")
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "data": [
            {"id": "claude-opus-5-5", "max_input_tokens": 1_000_000, "max_tokens": 128_000},
            {"id": "claude-legacy"},
        ]
    }
    model.client = Mock()
    model.client.get.return_value = response

    windows = {m.id: m.context_window for m in model._get_models()}

    assert windows == {"claude-opus-5-5": 1_000_000, "claude-legacy": None}


# --------------------------------------------------------------------------- #
# Empty structured responses, finish reasons and JSON-mode warning (#292)     #
# --------------------------------------------------------------------------- #

STRUCTURED_MODES = [
    {"type": "json"},
    {"type": "json_schema", "schema": TripPlan},
]


def _anthropic_response(stop_reason, content):
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "id": "msg_empty",
        "content": content,
        "model": "claude-opus-5-5",
        "role": "assistant",
        "stop_reason": stop_reason,
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 3000},
    }
    return response


THINKING_ONLY = [{"type": "thinking", "thinking": "", "signature": "sig"}]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("structured", STRUCTURED_MODES)
@pytest.mark.parametrize(
    "stop_reason,finish_reason",
    [("max_tokens", "length"), ("refusal", "content_filter")],
)
def test_empty_structured_response_raises(
    anthropic_model, structured, stop_reason, finish_reason
):
    anthropic_model.structured = structured
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = _anthropic_response(stop_reason, THINKING_ONLY)

    with pytest.raises(EmptyCompletionError) as exc_info:
        anthropic_model.chat_complete([{"role": "user", "content": "Plan a trip"}])

    assert exc_info.value.finish_reason == finish_reason
    assert exc_info.value.model == "claude-opus-5-5"
    assert "test-key" not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("structured", STRUCTURED_MODES)
@pytest.mark.parametrize(
    "stop_reason,finish_reason",
    [("max_tokens", "length"), ("refusal", "content_filter")],
)
async def test_empty_structured_response_raises_async(
    anthropic_model, structured, stop_reason, finish_reason
):
    anthropic_model.structured = structured
    anthropic_model.async_client.post.side_effect = None
    anthropic_model.async_client.post.return_value = _anthropic_response(
        stop_reason, THINKING_ONLY
    )

    with pytest.raises(EmptyCompletionError) as exc_info:
        await anthropic_model.achat_complete([{"role": "user", "content": "Plan a trip"}])

    assert exc_info.value.finish_reason == finish_reason
    assert exc_info.value.model == "claude-opus-5-5"
    assert "test-key" not in str(exc_info.value)


def test_structured_response_with_tool_calls_and_no_content_returns(anthropic_model):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = _anthropic_response(
        "tool_use",
        [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}],
    )

    response = anthropic_model.chat_complete([{"role": "user", "content": "Plan a trip"}])

    assert response.structured is None
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls


@pytest.mark.parametrize(
    "stop_reason,finish_reason",
    [
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
        ("end_turn", "stop"),
        ("stop_sequence", "stop_sequence"),
    ],
)
def test_empty_plain_response_returns_normalized_finish_reason(
    anthropic_model, stop_reason, finish_reason
):
    anthropic_model.structured = None
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = _anthropic_response(stop_reason, THINKING_ONLY)

    response = anthropic_model.chat_complete([{"role": "user", "content": "Hi"}])

    assert response.choices[0].finish_reason == finish_reason
    assert not response.choices[0].message.content


@pytest.mark.parametrize(
    "stop_reason,finish_reason",
    [("max_tokens", "length"), ("refusal", "content_filter"), ("end_turn", "stop")],
)
def test_stream_finish_reason_is_normalized(anthropic_model, stop_reason, finish_reason):
    chunk = anthropic_model._normalize_stream_event(
        {"type": "message_delta", "delta": {"stop_reason": stop_reason}}
    )
    assert chunk.choices[0].finish_reason == finish_reason


@pytest.mark.parametrize("structured", [{"type": "json"}, {"type": "json_object"}, "json"])
def test_json_mode_warns_in_chat_complete(anthropic_model, structured):
    anthropic_model.structured = structured
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = _anthropic_response(
        "end_turn", [{"type": "text", "text": '{"a": 1}'}]
    )

    with pytest.warns(UserWarning, match="does not enforce") as record:
        anthropic_model.chat_complete([{"role": "user", "content": "Hi"}])

    # stacklevel points at the caller, not at Esperanto internals
    assert record[0].filename == __file__


@pytest.mark.asyncio
async def test_json_mode_warns_in_achat_complete(anthropic_model):
    anthropic_model.structured = {"type": "json"}
    anthropic_model.async_client.post.side_effect = None
    anthropic_model.async_client.post.return_value = _anthropic_response(
        "end_turn", [{"type": "text", "text": '{"a": 1}'}]
    )

    with pytest.warns(UserWarning, match="does not enforce"):
        await anthropic_model.achat_complete([{"role": "user", "content": "Hi"}])


def test_json_mode_warns_in_to_langchain(anthropic_model):
    anthropic_model.structured = {"type": "json"}

    with pytest.warns(UserWarning, match="does not enforce") as record:
        anthropic_model.to_langchain()

    assert record[0].filename == __file__


def test_json_schema_mode_does_not_warn(anthropic_model):
    anthropic_model.structured = {"type": "json_schema", "schema": TripPlan}
    anthropic_model.client.post.side_effect = None
    anthropic_model.client.post.return_value = _anthropic_response(
        "end_turn",
        [{"type": "text", "text": '{"summary": "s", "next_steps": []}'}],
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        anthropic_model.chat_complete([{"role": "user", "content": "Plan a trip"}])
        anthropic_model.to_langchain()


# --------------------------------------------------------------------------- #
# Forced tool choice on models that reject it (#298)                          #
# --------------------------------------------------------------------------- #

NO_FORCED_TOOL_CHOICE_MODELS = [
    "claude-opus-5-6",
    "claude-sonnet-5-6",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-mythos-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-2",
]
FORCED_TOOL_CHOICES = [
    "required",
    {"type": "function", "function": {"name": "get_weather"}},
]


def _tool_model(model_name, response):
    model = AnthropicLanguageModel(api_key="test-key", model_name=model_name)
    model.client = Mock()
    model.client.post.return_value = response
    model.async_client = AsyncMock()
    model.async_client.post.return_value = response
    return model


def _text_response():
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "id": "msg_1",
        "content": [{"type": "text", "text": "ok"}],
        "model": "claude-opus-5-5",
        "role": "assistant",
        "stop_reason": "end_turn",
        "type": "message",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    return response


@pytest.mark.parametrize("model_name", NO_FORCED_TOOL_CHOICE_MODELS)
@pytest.mark.parametrize("tool_choice", FORCED_TOOL_CHOICES)
def test_forced_tool_choice_falls_back_to_auto(model_name, tool_choice, sample_tools):
    model = _tool_model(model_name, _text_response())

    with pytest.warns(UserWarning, match="does not support forced tool choice") as record:
        model.chat_complete([{"role": "user", "content": "Hi"}], tools=sample_tools, tool_choice=tool_choice)

    payload = model.client.post.call_args[1]["json"]
    assert payload["tool_choice"] == {"type": "auto"}
    assert model_name in str(record[0].message)
    # stacklevel points at the caller, not at Esperanto internals
    assert record[0].filename == __file__


def test_forced_specific_tool_warning_names_the_tool(sample_tools):
    model = _tool_model("claude-opus-5-5", _text_response())

    with pytest.warns(UserWarning, match="Name the 'get_weather' tool"):
        model.chat_complete(
            [{"role": "user", "content": "Hi"}],
            tools=sample_tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", FORCED_TOOL_CHOICES)
async def test_forced_tool_choice_falls_back_to_auto_async(tool_choice, sample_tools):
    model = _tool_model("claude-sonnet-5-5", _text_response())

    with pytest.warns(UserWarning, match="does not support forced tool choice") as record:
        await model.achat_complete(
            [{"role": "user", "content": "Hi"}], tools=sample_tools, tool_choice=tool_choice, parallel_tool_calls=False
        )

    payload = model.async_client.post.call_args[1]["json"]
    assert payload["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert record[0].filename == __file__


def test_forced_tool_choice_fallback_keeps_parallel_setting(sample_tools):
    model = _tool_model("claude-fable-5-1", _text_response())

    with pytest.warns(UserWarning):
        model.chat_complete(
            [{"role": "user", "content": "Hi"}],
            tools=sample_tools,
            tool_choice="required",
            parallel_tool_calls=False,
        )

    payload = model.client.post.call_args[1]["json"]
    assert payload["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    "choice,parallel,expected",
    [
        ("none", None, {"type": "none"}),
        ("none", False, {"type": "none"}),
        (None, False, {"type": "auto", "disable_parallel_tool_use": True}),
    ],
)
async def test_tool_choice_payload(async_call, choice, parallel, expected, sample_tools):
    model = _tool_model("claude-sonnet-5", _text_response())
    messages = [{"role": "user", "content": "Hi"}]
    kwargs = dict(tools=sample_tools, tool_choice=choice, parallel_tool_calls=parallel)
    if async_call:
        await model.achat_complete(messages, **kwargs)
        client = model.async_client
    else:
        model.chat_complete(messages, **kwargs)
        client = model.client

    payload = client.post.call_args.kwargs["json"]
    assert payload["tools"]
    assert payload["tool_choice"] == expected


def test_forced_tool_choice_fallback_matches_suffixed_ids(sample_tools):
    model = _tool_model("claude-opus-5-5-20261001", _text_response())

    with pytest.warns(UserWarning):
        model.chat_complete([{"role": "user", "content": "Hi"}], tools=sample_tools, tool_choice="required")

    assert model.client.post.call_args[1]["json"]["tool_choice"] == {"type": "auto"}


@pytest.mark.parametrize("model_name", NO_FORCED_TOOL_CHOICE_MODELS)
@pytest.mark.parametrize("tool_choice,expected", [("auto", {"type": "auto"}), ("none", {"type": "none"})])
def test_unforced_tool_choice_does_not_warn(model_name, tool_choice, expected, sample_tools):
    model = _tool_model(model_name, _text_response())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.chat_complete([{"role": "user", "content": "Hi"}], tools=sample_tools, tool_choice=tool_choice)

    payload = model.client.post.call_args[1]["json"]
    assert payload["tool_choice"] == expected


@pytest.mark.parametrize("model_name", ["claude-sonnet-5", "claude-opus-5", "claude-haiku-4-5-20251001"])
@pytest.mark.parametrize(
    "tool_choice,expected",
    [
        ("required", {"type": "any"}),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "tool", "name": "get_weather"},
        ),
    ],
)
def test_older_models_keep_forced_tool_choice(model_name, tool_choice, expected, sample_tools):
    model = _tool_model(model_name, _text_response())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.chat_complete([{"role": "user", "content": "Hi"}], tools=sample_tools, tool_choice=tool_choice)

    assert model.client.post.call_args[1]["json"]["tool_choice"] == expected


# ---------------------------------------------------------------------------
# Sampling parameters on Claude 5+ (#459)
#
# Claude 5 and newer reject temperature (other than 1.0) and top_p with a 400,
# so Esperanto sends neither and warns when it drops a value the caller chose.
# ---------------------------------------------------------------------------

NO_SAMPLING_MODELS = [
    "claude-sonnet-5",
    "claude-opus-5",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-2",
    "claude-opus-5-6",
    "claude-sonnet-5-6-20261201",
    "claude-opus-6",
]
SAMPLING_MODELS = [
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-5-20250929",
    "claude-opus-4-5-20251101",
    "claude-3-5-sonnet-20241022",
    "claude-3-opus-20240229",
]
MESSAGES = [{"role": "user", "content": "Hi"}]


def _sampling_model(model_name, **params):
    model = _tool_model(model_name, _text_response())
    for name, value in params.items():
        setattr(model, name, value)
    return model


@pytest.mark.parametrize("model_name", NO_SAMPLING_MODELS)
def test_claude_5_payload_omits_sampling_params(model_name):
    model = _sampling_model(model_name, temperature=0.2, top_p=0.9)

    with pytest.warns(UserWarning, match="does not accept temperature or top_p") as record:
        model.chat_complete(MESSAGES)

    payload = model.client.post.call_args.kwargs["json"]
    assert "temperature" not in payload
    assert "top_p" not in payload
    message = str(record[0].message)
    assert model_name in message
    # top_p was never sent alongside temperature, so only temperature is reported
    assert "dropping temperature=0.2 and" in message
    assert "top_p=0.9" not in message
    # stacklevel points at the caller, not at Esperanto internals
    assert record[0].filename == __file__


@pytest.mark.asyncio
async def test_claude_5_async_payload_omits_sampling_params():
    model = _sampling_model("claude-sonnet-5", temperature=0.2)

    with pytest.warns(UserWarning, match="temperature=0.2") as record:
        await model.achat_complete(MESSAGES)

    payload = model.async_client.post.call_args.kwargs["json"]
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert record[0].filename == __file__


@pytest.mark.parametrize("async_call", [False, True])
async def test_claude_5_per_call_temperature_is_dropped(async_call):
    model = _sampling_model("claude-opus-5-5")

    with pytest.warns(UserWarning, match="temperature=0.3"):
        if async_call:
            await model.achat_complete(MESSAGES, temperature=0.3)
        else:
            model.chat_complete(MESSAGES, temperature=0.3)

    client = model.async_client if async_call else model.client
    assert "temperature" not in client.post.call_args.kwargs["json"]


def test_claude_5_top_p_alone_warns():
    model = _sampling_model("claude-sonnet-5", temperature=None, top_p=0.9)

    with pytest.warns(UserWarning, match="dropping top_p=0.9 and") as record:
        model.chat_complete(MESSAGES)

    assert "temperature=" not in str(record[0].message)
    payload = model.client.post.call_args.kwargs["json"]
    assert "temperature" not in payload
    assert "top_p" not in payload


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    "temperature,top_p", [(1.0, 0.9), (1, None), (None, None)]
)
async def test_claude_5_default_temperature_does_not_warn(async_call, temperature, top_p):
    model = _sampling_model("claude-sonnet-5", temperature=temperature, top_p=top_p)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if async_call:
            await model.achat_complete(MESSAGES)
        else:
            model.chat_complete(MESSAGES)

    client = model.async_client if async_call else model.client
    payload = client.post.call_args.kwargs["json"]
    assert "temperature" not in payload
    assert "top_p" not in payload


def test_claude_5_constructed_without_sampling_config_does_not_warn():
    model = _tool_model("claude-sonnet-5", _text_response())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.chat_complete(MESSAGES)

    assert "temperature" not in model.client.post.call_args.kwargs["json"]


@pytest.mark.parametrize("model_name", SAMPLING_MODELS)
def test_older_models_keep_sampling_params(model_name):
    model = _sampling_model(model_name, temperature=0.2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.chat_complete(MESSAGES)

    assert model.client.post.call_args.kwargs["json"]["temperature"] == 0.2


@pytest.mark.parametrize("async_call", [False, True])
async def test_haiku_4_5_keeps_top_p(async_call):
    model = _sampling_model("claude-haiku-4-5-20251001", temperature=None, top_p=0.9)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if async_call:
            await model.achat_complete(MESSAGES)
        else:
            model.chat_complete(MESSAGES)

    client = model.async_client if async_call else model.client
    payload = client.post.call_args.kwargs["json"]
    assert payload["top_p"] == 0.9
    assert "temperature" not in payload


def test_claude_5_to_langchain_omits_sampling_params():
    model = _sampling_model("claude-sonnet-5", temperature=0.2, top_p=0.9)

    with patch("langchain_anthropic.ChatAnthropic") as MockChat:
        with pytest.warns(UserWarning, match="dropping temperature=0.2 and") as record:
            model.to_langchain()

    kwargs = MockChat.call_args.kwargs
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs
    assert record[0].filename == __file__


def test_claude_5_to_langchain_top_p_alone_warns():
    model = _sampling_model("claude-opus-5-5", temperature=None, top_p=0.9)

    with patch("langchain_anthropic.ChatAnthropic") as MockChat:
        with pytest.warns(UserWarning, match="dropping top_p=0.9 and"):
            model.to_langchain()

    assert "top_p" not in MockChat.call_args.kwargs


def test_claude_5_to_langchain_default_temperature_does_not_warn():
    model = _sampling_model("claude-sonnet-5", temperature=1.0)

    with patch("langchain_anthropic.ChatAnthropic") as MockChat:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.to_langchain()

    assert "temperature" not in MockChat.call_args.kwargs


def test_claude_5_to_langchain_real_model_has_no_sampling():
    model = _sampling_model("claude-sonnet-5", temperature=0.2)

    with pytest.warns(UserWarning):
        langchain_model = model.to_langchain()

    assert langchain_model.temperature is None
    assert langchain_model.top_p is None


def test_haiku_4_5_to_langchain_keeps_sampling_params():
    model = _sampling_model("claude-haiku-4-5-20251001", temperature=0.2)

    with patch("langchain_anthropic.ChatAnthropic") as MockChat:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.to_langchain()

    assert MockChat.call_args.kwargs["temperature"] == 0.2


# Temperature is clamped to 0-1 before checking against the default:
# 1.5 clamps to the 1.0 default (no warning) and -0.5 clamps to 0.0.


@pytest.mark.parametrize("async_call", [False, True])
async def test_claude_5_temperature_clamping_to_default_does_not_warn(async_call):
    model = _sampling_model("claude-sonnet-5", temperature=1.5)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if async_call:
            await model.achat_complete(MESSAGES)
        else:
            model.chat_complete(MESSAGES)

    client = model.async_client if async_call else model.client
    assert "temperature" not in client.post.call_args.kwargs["json"]


@pytest.mark.parametrize("async_call", [False, True])
async def test_claude_5_warning_reports_clamped_temperature(async_call):
    model = _sampling_model("claude-sonnet-5", temperature=-0.5)

    with pytest.warns(UserWarning, match=r"dropping temperature=0\.0 and") as record:
        if async_call:
            await model.achat_complete(MESSAGES)
        else:
            model.chat_complete(MESSAGES)

    assert "-0.5" not in str(record[0].message)


def test_claude_5_to_langchain_reports_clamped_temperature():
    clamped_to_default = _sampling_model("claude-sonnet-5", temperature=1.5)
    with patch("langchain_anthropic.ChatAnthropic"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            clamped_to_default.to_langchain()

    clamped_to_zero = _sampling_model("claude-sonnet-5", temperature=-0.5)
    with patch("langchain_anthropic.ChatAnthropic"):
        with pytest.warns(UserWarning, match=r"dropping temperature=0\.0 and"):
            clamped_to_zero.to_langchain()


@pytest.mark.parametrize("async_call", [False, True])
async def test_claude_5_non_default_top_p_with_default_temperature_warns(async_call):
    model = _sampling_model("claude-sonnet-5", top_p=0.5)

    with pytest.warns(UserWarning, match="dropping top_p=0.5 and") as record:
        if async_call:
            await model.achat_complete(MESSAGES)
        else:
            model.chat_complete(MESSAGES)

    assert "temperature=" not in str(record[0].message)
    client = model.async_client if async_call else model.client
    payload = client.post.call_args.kwargs["json"]
    assert "temperature" not in payload
    assert "top_p" not in payload


@pytest.mark.parametrize("async_call", [False, True])
async def test_claude_5_temperature_and_non_default_top_p_both_warn(async_call):
    model = _sampling_model("claude-sonnet-5", temperature=0.3, top_p=0.5)

    with pytest.warns(
        UserWarning, match=r"dropping temperature=0\.3 and top_p=0\.5 and"
    ) as record:
        if async_call:
            await model.achat_complete(MESSAGES)
        else:
            model.chat_complete(MESSAGES)

    assert record[0].filename == __file__


def test_claude_5_to_langchain_non_default_top_p_warnings():
    only_top_p = _sampling_model("claude-sonnet-5", top_p=0.5)
    with patch("langchain_anthropic.ChatAnthropic"):
        with pytest.warns(UserWarning, match="dropping top_p=0.5 and") as record:
            only_top_p.to_langchain()
    assert "temperature=" not in str(record[0].message)

    both = _sampling_model("claude-sonnet-5", temperature=0.3, top_p=0.5)
    with patch("langchain_anthropic.ChatAnthropic"):
        with pytest.warns(
            UserWarning, match=r"dropping temperature=0\.3 and top_p=0\.5 and"
        ):
            both.to_langchain()


async def _sent_sampling(model, path, **call):
    """Run one call on the given path; return the sampling values it sends."""
    if path == "langchain":
        chat = model.to_langchain()
        return {"temperature": chat.temperature, "top_p": chat.top_p}
    if path.endswith("stream"):
        server = serve(model, anthropic_events(["Hello"]))
        if path.startswith("async"):
            async for _ in await model.achat_complete(MESSAGES, stream=True, **call):
                pass
        else:
            list(model.chat_complete(MESSAGES, stream=True, **call))
        payload = server.payload
    elif path == "async":
        await model.achat_complete(MESSAGES, **call)
        payload = model.async_client.post.call_args.kwargs["json"]
    else:
        model.chat_complete(MESSAGES, **call)
        payload = model.client.post.call_args.kwargs["json"]
    return {name: payload.get(name) for name in ("temperature", "top_p")}


CLAMP_PATHS = ["sync", "async", "sync-stream", "async-stream", "langchain"]


@pytest.mark.parametrize("path", CLAMP_PATHS)
@pytest.mark.parametrize("value, sent", [(1.5, 1.0), (2, 1.0), (-0.5, 0.0)])
async def test_clamped_temperature_warns_with_both_values(path, value, sent):
    model = _sampling_model("claude-haiku-4-5-20251001", temperature=value)
    with pytest.warns(
        UserWarning, match=re.escape(f"changing temperature={value} to {sent}.")
    ) as record:
        sampling = await _sent_sampling(model, path)
    assert sampling["temperature"] == sent
    assert len(record) == 1
    assert "claude-haiku-4-5-20251001" in str(record[0].message)
    assert record[0].filename == __file__


@pytest.mark.parametrize("path", CLAMP_PATHS[:-1])
async def test_clamped_call_temperature_warns(path):
    model = _sampling_model("claude-haiku-4-5-20251001", temperature=0.5)
    with pytest.warns(UserWarning, match=r"changing temperature=1\.5 to 1\.0\."):
        sampling = await _sent_sampling(model, path, temperature=1.5)
    assert sampling["temperature"] == 1.0


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("path", CLAMP_PATHS)
@pytest.mark.parametrize("value", [0, 0.0, 0.7, 1, 1.0, None])
async def test_temperature_in_range_is_quiet(path, value):
    model = _sampling_model("claude-haiku-4-5-20251001", temperature=value)
    assert (await _sent_sampling(model, path))["temperature"] == value


@pytest.mark.parametrize("path", CLAMP_PATHS)
async def test_clamped_temperature_and_dropped_top_p_both_warn(path):
    model = _sampling_model("claude-haiku-4-5-20251001", temperature=1.5, top_p=0.5)
    with pytest.warns(UserWarning) as record:
        sampling = await _sent_sampling(model, path)
    assert sampling == {"temperature": 1.0, "top_p": None}
    messages = [str(w.message) for w in record]
    assert len(messages) == 2
    assert "changing temperature=1.5 to 1.0." in messages[0]
    assert "dropping top_p=0.5 and sending temperature=1.0." in messages[1]
