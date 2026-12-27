"""Anthropic language model implementation."""

import json
import logging
import os
import re
import time
import uuid
import warnings
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Dict,
    Generator,
    List,
    Optional,
    Union,
)

import httpx

from esperanto.common_types import (
    ChatCompletion,
    ChatCompletionChunk,
    Choice,
    DeltaMessage,
    FunctionCall,
    Message,
    Model,
    StreamChoice,
    Tool,
    ToolCall,
    Usage,
)
from esperanto.common_types.validation import (
    validate_tool_calls as _validate_tool_calls,
)
from esperanto.providers.llm.base import LanguageModel
from esperanto.providers.llm.structured_output import (
    ResolvedStructuredOutput,
    apply_structured_output,
    resolve_structured_output,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from langchain_anthropic import ChatAnthropic

# Known Anthropic models and their context windows (max input tokens), as
# reported by the Models API. Used when the live /models call is unavailable
# and by static model discovery.
ANTHROPIC_MODELS = (
    ("claude-opus-5-5", 1_000_000),
    ("claude-sonnet-5-5", 1_000_000),
    ("claude-fable-5-2", 1_000_000),
    ("claude-fable-5-1", 1_000_000),
    ("claude-opus-5", 1_000_000),
    ("claude-sonnet-5", 1_000_000),
    ("claude-opus-4-5-20251101", 200_000),
    ("claude-sonnet-4-5-20250929", 1_000_000),
    ("claude-haiku-4-5-20251001", 200_000),
)

# Models that reject forced tool use (tool_choice "any" / "tool") with a 400.
# Matched by prefix so suffixed or dated variants are covered.
_NO_FORCED_TOOL_CHOICE_PREFIXES = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-mythos-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-2",
)


def _rejects_forced_tool_choice(model_name: str) -> bool:
    """Whether the model rejects tool_choice "any" / "tool"."""
    return bool(model_name) and model_name.startswith(_NO_FORCED_TOOL_CHOICE_PREFIXES)


# Claude model generation, from current ids ("claude-sonnet-5-5",
# "claude-haiku-4-5-20251001") and legacy ones ("claude-3-5-sonnet-20241022").
_CLAUDE_GENERATION = re.compile(r"^claude-(?:[a-z]+-)?(\d{1,2})(?!\d)")

# Claude 5 and newer reject temperature (other than 1.0) and top_p with a 400.
# Matched by generation so new 5.x releases are covered without a code change.
_FIRST_GENERATION_WITHOUT_SAMPLING = 5


def _rejects_sampling_params(model_name: str) -> bool:
    """Whether the model rejects the temperature and top_p sampling parameters."""
    match = _CLAUDE_GENERATION.match(model_name or "")
    return match is not None and int(match.group(1)) >= _FIRST_GENERATION_WITHOUT_SAMPLING


# Esperanto's own top_p default. Dropping it alongside the default temperature
# is not reported on Claude 4.x or Claude 5+; an explicit top_p=0.9 cannot be
# told apart from it.
_DEFAULT_TOP_P = LanguageModel.top_p


def _warn_dropped_sampling_params(
    model_name: str,
    temperature: Optional[float],
    top_p: Optional[float],
    stacklevel: int,
) -> None:
    """Warn about sampling values dropped for a model that rejects them.

    A temperature that clamps to 1.0 (the model's own default) is not reported.
    When ``temperature`` is set, a non-default ``top_p`` is still named so a
    caller's choice is not hidden behind the default ``temperature=1.0``; an
    explicit ``top_p=0.9`` cannot be told apart from Esperanto's default and
    stays quiet. When ``temperature`` is ``None``, any ``top_p`` (including
    ``0.9``) is reported.
    """
    dropped_parts: List[str] = []
    if temperature is not None:
        clamped = max(0.0, min(1.0, float(temperature)))
        if clamped != 1.0:
            dropped_parts.append(f"temperature={clamped}")
        if top_p is not None and top_p != _DEFAULT_TOP_P:
            dropped_parts.append(f"top_p={top_p}")
    elif top_p is not None:
        dropped_parts.append(f"top_p={top_p}")
    if dropped_parts:
        dropped = " and ".join(dropped_parts)
        warnings.warn(
            f"Anthropic model '{model_name}' does not accept temperature or top_p; "
            f"dropping {dropped} and using the model's default sampling.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )


def _clamp_temperature(model_name: str, temperature: float, stacklevel: int) -> float:
    """Return the temperature to send to Claude 4.x and older, which take 0-1.

    Warns with the original and the sent value when they differ.
    """
    sent = max(0.0, min(1.0, float(temperature)))
    if sent != temperature:
        warnings.warn(
            f"Anthropic model '{model_name}' accepts a temperature from 0.0 to 1.0; "
            f"changing temperature={temperature} to {sent}.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )
    return sent


def _warn_dropped_top_p(
    model_name: str,
    sent_temperature: float,
    top_p: float,
    stacklevel: int,
) -> None:
    """Warn that ``top_p`` was dropped because ``temperature`` is also set.

    Claude 4.x and older reject the two together, so the request builder sends
    ``temperature`` only; ``sent_temperature`` is the value actually sent. A ``top_p`` equal to Esperanto's default is dropped on
    every call that keeps the default temperature and is not reported; an
    explicit ``top_p=0.9`` cannot be told apart from it.
    """
    if top_p == _DEFAULT_TOP_P:
        return
    warnings.warn(
        f"Anthropic model '{model_name}' does not accept temperature and top_p "
        f"together; dropping top_p={top_p} and sending "
        f"temperature={sent_temperature}. "
        "Set temperature=None to send top_p instead.",
        UserWarning,
        stacklevel=stacklevel + 1,
    )


# Anthropic stop_reason values mapped to the OpenAI finish_reason vocabulary
# used by the other providers. Unlisted values pass through unchanged.
_FINISH_REASONS = {
    "end_turn": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "content_filter",
}

_JSON_MODE_WARNING = (
    'Anthropic does not enforce structured={"type": "json"}; output is '
    'prompt-guided only. Use {"type": "json_schema", "schema": ...} for '
    "guaranteed JSON (requires a Claude 4.5 model or newer)."
)


def _warn_if_json_mode(resolved_structured: Optional[ResolvedStructuredOutput]) -> None:
    """Warn that JSON mode is best-effort on Anthropic (only json_schema is enforced)."""
    if resolved_structured and resolved_structured.mode == "json_object":
        warnings.warn(_JSON_MODE_WARNING, UserWarning, stacklevel=3)


@dataclass
class AnthropicLanguageModel(LanguageModel):
    """Anthropic language model implementation."""

    def __post_init__(self):
        """Initialize HTTP clients."""
        super().__post_init__()
        self.api_key = self.api_key or os.getenv("ANTHROPIC_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Anthropic API key not found. Set the ANTHROPIC_API_KEY environment variable."
            )

        # Set base URL
        self.base_url = (self.base_url or "https://api.anthropic.com/v1").rstrip("/")

        # Initialize HTTP clients with configurable timeout
        self._create_http_clients()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for Anthropic API requests."""
        return {
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle HTTP error responses."""
        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Anthropic API error: {error_message}")

    def _convert_tools_to_anthropic(
        self, tools: Optional[List[Tool]]
    ) -> Optional[List[Dict[str, Any]]]:
        """Convert Esperanto tools to Anthropic format.

        Args:
            tools: List of Esperanto Tool objects.

        Returns:
            List of tools in Anthropic API format, or None if no tools provided.
        """
        if not tools:
            return None
        return [
            {
                "name": tool.function.name,
                "description": tool.function.description,
                "input_schema": tool.function.parameters,
            }
            for tool in tools
        ]

    def _convert_tool_choice_to_anthropic(
        self,
        tool_choice: Optional[Union[str, Dict[str, Any]]],
        parallel_tool_calls: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Convert tool_choice to Anthropic format.

        Args:
            tool_choice: The tool choice setting (Esperanto/OpenAI format).
            parallel_tool_calls: Whether to allow parallel tool calls.

        Returns:
            Tool choice in Anthropic format, or None if not configured.
        """
        if tool_choice is None and parallel_tool_calls is None:
            return None

        result: Dict[str, Any] = {}

        if tool_choice == "auto":
            result["type"] = "auto"
        elif tool_choice == "required":
            result["type"] = "any"
        elif tool_choice == "none":
            return {"type": "none"}
        elif isinstance(tool_choice, dict):
            # Handle specific tool: {"type": "function", "function": {"name": "..."}}
            func_info = tool_choice.get("function", {})
            tool_name = func_info.get("name")
            if tool_name:
                result["type"] = "tool"
                result["name"] = tool_name
        elif tool_choice is not None:
            # Pass through if it's already in Anthropic format
            result["type"] = str(tool_choice)

        # Newer models reject forced tool use. Fall back to "auto" so code that
        # works on other providers keeps working, and warn that the tool call
        # is no longer guaranteed.
        if result.get("type") in ("any", "tool"):
            model_name = self.get_model_name()
            if _rejects_forced_tool_choice(model_name):
                tool_name = result.pop("name", None)
                result["type"] = "auto"
                hint = (
                    f" Name the '{tool_name}' tool in the prompt to steer the model."
                    if tool_name
                    else ""
                )
                warnings.warn(
                    f"Anthropic model '{model_name}' does not support forced tool "
                    f"choice; sending tool_choice='auto' instead, so a tool call is "
                    f"no longer guaranteed.{hint} For guaranteed JSON output, use "
                    'structured={"type": "json_schema", ...}.',
                    UserWarning,
                    stacklevel=4,
                )

        # Handle parallel tool calls - Anthropic uses disable_parallel_tool_use
        if parallel_tool_calls is False:
            result.setdefault("type", "auto")
            result["disable_parallel_tool_use"] = True

        return result if result else None

    def _get_models(self) -> List[Model]:
        """List all available models for this provider."""
        try:
            response = self.client.get(
                f"{self.base_url}/models",
                headers=self._get_headers(),
                params={"limit": 1000},
            )
            self._handle_error(response)
            
            models_data = response.json()
            return [
                Model(
                    id=model["id"],
                    owned_by="Anthropic",
                    context_window=model.get("max_input_tokens"),
                )
                for model in models_data.get("data", [])
            ]
        except Exception:
            # Fallback to known models if API call fails
            return [
                Model(id=model_id, owned_by="Anthropic", context_window=context_window)
                for model_id, context_window in ANTHROPIC_MODELS
            ]

    def _prepare_messages(
        self, messages: List[Dict[str, Any]]
    ) -> tuple[Optional[Union[str, List[Dict[str, Any]]]], List[Dict[str, Any]]]:
        """Handle Anthropic-specific message preparation.

        Converts messages to Anthropic format, including handling:
        - System messages (extracted separately)
        - Tool result messages (converted to tool_result content blocks)
        - Assistant messages with tool_calls (converted to tool_use content blocks)

        Args:
            messages: List of messages in Esperanto/OpenAI format.

        Returns:
            Tuple of (system_message, formatted_messages) for Anthropic API.
        """
        instructions = []
        formatted_messages: List[Dict[str, Any]] = []

        for msg in self._normalize_tool_calls(messages):
            role = msg.get("role", "")

            if role == "system":
                if msg.get("content") is not None:
                    instructions.append(msg["content"])

            elif role == "tool":
                # Convert tool result to Anthropic's tool_result format
                formatted_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id"),
                        "content": msg.get("content", ""),
                    }]
                })

            elif role == "assistant" and msg.get("tool_calls"):
                # Convert assistant tool_calls to Anthropic's tool_use format
                content: List[Dict[str, Any]] = []

                # Add text content if present
                if msg.get("content"):
                    content.append({"type": "text", "text": msg["content"]})

                # Add tool_use blocks for each tool call
                for tc in msg["tool_calls"]:
                    tc_id = tc.get("id", "")
                    func_info = tc.get("function", {})
                    func_name = func_info.get("name", "")
                    func_args = func_info.get("arguments", "{}")

                    # Parse arguments JSON to dict (Anthropic expects dict, not JSON string)
                    try:
                        args_dict = json.loads(func_args) if isinstance(func_args, str) else func_args
                    except json.JSONDecodeError:
                        args_dict = {}

                    content.append({
                        "type": "tool_use",
                        "id": tc_id,
                        "name": func_name,
                        "input": args_dict,
                    })

                formatted_messages.append({"role": "assistant", "content": content})

            else:
                # Regular user or assistant message
                formatted_messages.append({
                    "role": "assistant" if role == "assistant" else "user",
                    "content": msg.get("content", ""),
                })

        if not instructions:
            return None, formatted_messages
        if all(isinstance(item, str) for item in instructions):
            return "\n\n".join(instructions), formatted_messages

        # Keep native Anthropic content blocks (including cache controls) intact.
        blocks = []
        for item in instructions:
            if isinstance(item, list):
                blocks.extend(item)
            else:
                blocks.append({"type": "text", "text": item})
        return blocks, formatted_messages

    def _normalize_response(self, response_data: Dict[str, Any]) -> ChatCompletion:
        """Normalize Anthropic response to our format.

        Handles both text content and tool_use blocks from Anthropic responses.
        """
        created = int(time.time())
        content_blocks = response_data.get("content", [])

        # Extract text content and tool calls
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []

        for block in content_blocks:
            block_type = block.get("type")

            if block_type == "text":
                text_parts.append(block.get("text", ""))

            elif block_type == "tool_use":
                # Convert Anthropic tool_use to Esperanto ToolCall
                # Note: Anthropic uses "input" as dict, we store as JSON string
                tool_input = block.get("input", {})
                arguments_str = json.dumps(tool_input) if isinstance(tool_input, dict) else str(tool_input)

                tool_calls.append(
                    ToolCall(
                        id=block.get("id", str(uuid.uuid4())),
                        type="function",
                        function=FunctionCall(
                            name=block.get("name", ""),
                            arguments=arguments_str,
                        ),
                    )
                )

        # Combine text parts
        content_text = "".join(text_parts) if text_parts else None

        # Map Anthropic stop_reason to standard finish_reason
        stop_reason = response_data.get("stop_reason", "stop")
        finish_reason = _FINISH_REASONS.get(stop_reason, stop_reason)

        return ChatCompletion(
            id=response_data.get("id", str(uuid.uuid4())),
            choices=[
                Choice(
                    index=0,
                    message=Message(
                        content=content_text,
                        role="assistant",
                        tool_calls=tool_calls if tool_calls else None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            created=created,
            model=response_data.get("model", self.get_model_name()),
            provider=self.provider,
            usage=Usage(
                completion_tokens=response_data.get("usage", {}).get("output_tokens", 0),
                prompt_tokens=response_data.get("usage", {}).get("input_tokens", 0),
                total_tokens=response_data.get("usage", {}).get("input_tokens", 0) + response_data.get("usage", {}).get("output_tokens", 0),
            ),
        )

    def _parse_sse_stream(self, response: httpx.Response) -> Generator[Dict[str, Any], None, None]:
        """Parse Server-Sent Events stream from Anthropic."""
        for chunk in response.iter_text():
            for line in chunk.split('\n'):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("data: "):
                    data = line[6:]  # Remove "data: " prefix
                    if data.strip() == "[DONE]":
                        break
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        continue

    async def _parse_sse_stream_async(self, response: httpx.Response) -> AsyncGenerator[Dict[str, Any], None]:
        """Parse Server-Sent Events stream from Anthropic asynchronously."""
        async for chunk in response.aiter_text():
            for line in chunk.split('\n'):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("data: "):
                    data = line[6:]  # Remove "data: " prefix
                    if data.strip() == "[DONE]":
                        return
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        continue

    def _normalize_stream_event(self, event_data: Dict[str, Any]) -> Optional[ChatCompletionChunk]:
        """Normalize Anthropic stream event to our format.

        Handles:
        - content_block_delta with text: Regular text streaming
        - content_block_start with tool_use: Start of a tool call
        - content_block_delta with input_json_delta: Tool call argument chunks
        - message_delta: Message completion with stop_reason
        """
        event_type = event_data.get("type")

        # Handle content block start (for tool_use blocks)
        if event_type == "content_block_start":
            content_block = event_data.get("content_block", {})
            block_type = content_block.get("type")

            if block_type == "tool_use":
                # Start of a tool call - emit the tool call info
                block_index = event_data.get("index", 0)
                return ChatCompletionChunk(
                    id=str(uuid.uuid4()),
                    choices=[
                        StreamChoice(
                            index=0,
                            delta=DeltaMessage(
                                content=None,
                                role="assistant",
                                tool_calls=[ToolCall(
                                    id=content_block.get("id", ""),
                                    type="function",
                                    function=FunctionCall(
                                        name=content_block.get("name", ""),
                                        arguments="",
                                    ),
                                    index=block_index,
                                )],
                            ),
                            finish_reason=None,
                        )
                    ],
                    created=int(time.time()),
                    model=self.get_model_name(),
                )

        # Handle content delta events
        elif event_type == "content_block_delta":
            delta = event_data.get("delta", {})
            delta_type = delta.get("type")

            if delta_type == "text_delta" or "text" in delta:
                # Text content delta
                text_content = delta.get("text", "")
                return ChatCompletionChunk(
                    id=str(uuid.uuid4()),
                    choices=[
                        StreamChoice(
                            index=0,
                            delta=DeltaMessage(
                                content=text_content,
                                role="assistant",
                            ),
                            finish_reason=None,
                        )
                    ],
                    created=int(time.time()),
                    model=self.get_model_name(),
                )

            elif delta_type == "input_json_delta":
                # Tool call arguments delta
                # Note: In streaming, we emit partial tool call updates. The index
                # corresponds to the content block index from Anthropic.
                block_index = event_data.get("index", 0)
                partial_json = delta.get("partial_json", "")
                # We need to include all required fields for ToolCall validation.
                # Use empty id/name for delta updates - these are only valid as
                # incremental updates to be accumulated by the client.
                return ChatCompletionChunk(
                    id=str(uuid.uuid4()),
                    choices=[
                        StreamChoice(
                            index=0,
                            delta=DeltaMessage(
                                content=None,
                                role="assistant",
                                tool_calls=[ToolCall(
                                    id="",
                                    type="function",
                                    function=FunctionCall(
                                        name="",
                                        arguments=partial_json,
                                    ),
                                    index=block_index,
                                )],
                            ),
                            finish_reason=None,
                        )
                    ],
                    created=int(time.time()),
                    model=self.get_model_name(),
                )

        # Handle message completion event
        elif event_type == "message_delta":
            delta = event_data.get("delta", {})
            stop_reason = delta.get("stop_reason", "stop")
            # Map Anthropic stop_reason to standard finish_reason
            finish_reason = _FINISH_REASONS.get(stop_reason, stop_reason)

            return ChatCompletionChunk(
                id=str(uuid.uuid4()),
                choices=[
                    StreamChoice(
                        index=0,
                        delta=DeltaMessage(
                            content=None,
                            role="assistant",
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                created=int(time.time()),
                model=self.get_model_name(),
            )

        # Ignore other event types (message_start, content_block_stop, message_stop, ping)
        return None

    # Removed the faulty _prepare_api_kwargs method

    def _get_api_kwargs(self, exclude_stream: bool = False) -> Dict[str, Any]:
        """Get kwargs for API calls, filtering out provider-specific args."""
        kwargs = self.get_completion_kwargs()

        # Remove provider-specific kwargs that Anthropic doesn't expect
        kwargs.pop("model_name", None)
        kwargs.pop("api_key", None)
        kwargs.pop("base_url", None)
        kwargs.pop("organization", None)

        # Handle streaming
        if exclude_stream:
            kwargs.pop("streaming", None)
        elif "streaming" in kwargs:
            kwargs["stream"] = kwargs.pop("streaming")

        # Handle temperature - Anthropic expects 0-1 range
        if "temperature" in kwargs:
            temp = kwargs["temperature"]
            if temp is not None:
                kwargs["temperature"] = max(0.0, min(1.0, float(temp)))

        # Handle max_tokens - required by Anthropic
        if "max_tokens" in kwargs:
            max_tokens = kwargs["max_tokens"]
            if max_tokens is not None:
                kwargs["max_tokens"] = int(max_tokens)

        return kwargs

    def get_model_name(self) -> str:
        """Get the model name to use."""
        return self.model_name or self._get_default_model()

    def _get_default_model(self) -> str:
        """Get the default model name."""
        return "claude-sonnet-5"

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return "anthropic"

    def _create_request_payload(
        self,
        messages: List[Dict[str, Any]],
        stream: bool = False,
        tools: Optional[List[Tool]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        parallel_tool_calls: Optional[bool] = None,
        resolved_structured: Optional[ResolvedStructuredOutput] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Create request payload for Anthropic API.

        Args:
            messages: List of messages in the conversation.
            stream: Whether to stream the response.
            tools: List of tools the model can call.
            tool_choice: Controls tool usage.
            parallel_tool_calls: Whether to allow parallel tool calls.
            resolved_structured: Pre-resolved structured output configuration.
            max_tokens: Per-call override for max_tokens.
            temperature: Per-call override for temperature.
            top_p: Per-call override for top_p.

        Returns:
            Request payload dict for Anthropic API.
        """
        system_message, formatted_messages = self._prepare_messages(messages)

        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        effective_temperature = temperature if temperature is not None else self.temperature
        effective_top_p = top_p if top_p is not None else self.top_p

        payload: Dict[str, Any] = {
            "model": self.get_model_name(),
            "messages": formatted_messages,
            "max_tokens": effective_max_tokens or 1024,
        }

        if system_message:
            payload["system"] = system_message

        # Claude 5+ rejects sampling parameters: send neither.
        # Older models do not allow both temperature and top_p: prioritize
        # temperature if both are provided, and warn (D-003).
        if _rejects_sampling_params(payload["model"]):
            _warn_dropped_sampling_params(
                payload["model"], effective_temperature, effective_top_p, stacklevel=3
            )
        elif effective_temperature is not None:
            sent_temperature = _clamp_temperature(
                payload["model"], effective_temperature, stacklevel=3
            )
            if effective_top_p is not None:
                _warn_dropped_top_p(
                    payload["model"],
                    sent_temperature,
                    effective_top_p,
                    stacklevel=3,
                )
            payload["temperature"] = sent_temperature
        elif effective_top_p is not None:
            payload["top_p"] = float(effective_top_p)

        if stream:
            payload["stream"] = True

        # Add tools if provided
        if tools:
            payload["tools"] = self._convert_tools_to_anthropic(tools)

        # Add tool_choice if provided
        anthropic_tool_choice = self._convert_tool_choice_to_anthropic(
            tool_choice, parallel_tool_calls
        )
        if anthropic_tool_choice:
            payload["tool_choice"] = anthropic_tool_choice

        if resolved_structured and resolved_structured.is_schema_mode:
            schema_payload = (
                resolved_structured.response_format
                .get("json_schema", {})
                .get("schema")
            )
            if isinstance(schema_payload, dict):
                payload["output_config"] = {
                    "format": {
                        "type": "json_schema",
                        "schema": schema_payload,
                    }
                }

        return payload

    def chat_complete(
        self,
        messages: List[Dict[str, Any]],
        stream: Optional[bool] = None,
        tools: Optional[List[Tool]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        parallel_tool_calls: Optional[bool] = None,
        validate_tool_calls: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Union[ChatCompletion, Generator[ChatCompletionChunk, None, None]]:
        """Send a chat completion request.

        Args:
            messages: List of messages in the conversation. Messages can include
                tool call results with role="tool" and tool_call_id.
            stream: Whether to stream the response. If None, uses the instance's
                streaming setting.
            tools: List of tools the model can call. If None, uses instance tools.
            tool_choice: Controls tool usage. Values:
                - "auto": Model decides whether to call tools (default)
                - "required": Model must call at least one tool
                - "none": Model cannot call tools
                - {"type": "function", "function": {"name": "..."}}: Force specific tool
            parallel_tool_calls: Whether to allow multiple tool calls in one response.
                None uses provider default (usually True). Set False to force single
                tool call per response.
            validate_tool_calls: If True, validate tool call arguments against the
                tool's JSON schema. Raises ToolCallValidationError on validation
                failure. Requires jsonschema package.
            max_tokens: Per-call override for max_tokens. If None, uses instance value.
            temperature: Per-call override for temperature. If None, uses instance value.
            top_p: Per-call override for top_p. If None, uses instance value.

                Note: Anthropic rejects API requests where both ``temperature``
                and ``top_p`` are set (see issue #100). When the resolved
                payload contains both, ``top_p`` is dropped with a
                ``UserWarning`` unless it is Esperanto's default. Per-call values participate in the conflict on
                the same footing as instance values — there is no per-call
                way to disable an instance-level ``temperature``. If you need
                to use ``top_p`` exclusively, construct the model without
                ``temperature`` (or set ``model.temperature = None``) before
                calling chat_complete.

                Claude 5 and newer models reject both parameters, so neither
                is sent to them. A ``UserWarning`` names the dropped values,
                except the default ``temperature=1.0``, which is the model's
                own default.

        Returns:
            Either a ChatCompletion or a Generator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)

        should_stream = stream if stream is not None else self.streaming
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
        _warn_if_json_mode(resolved_structured)

        if resolved_structured and resolved_structured.is_schema_mode and should_stream:
            raise ValueError(
                "structured type 'json_schema' is not supported with streaming. "
                "Set stream=False."
            )

        # Resolve per-call overrides
        effective_max_tokens = self._resolve_max_tokens(max_tokens)
        effective_temperature = self._resolve_temperature(temperature)
        effective_top_p = self._resolve_top_p(top_p)

        # Resolve tool configuration
        resolved_tools = self._resolve_tools(tools)
        resolved_tool_choice = self._resolve_tool_choice(tool_choice)
        resolved_parallel = self._resolve_parallel_tool_calls(parallel_tool_calls)

        payload = self._create_request_payload(
            messages,
            should_stream,
            tools=resolved_tools,
            tool_choice=resolved_tool_choice,
            parallel_tool_calls=resolved_parallel,
            resolved_structured=resolved_structured,
            max_tokens=effective_max_tokens,
            temperature=effective_temperature,
            top_p=effective_top_p,
        )

        # Make HTTP request
        response = self.client.post(
            f"{self.base_url}/messages",
            headers=self._get_headers(),
            json=payload
        )
        self._handle_error(response)

        if should_stream:
            def generate():
                for event_data in self._parse_sse_stream(response):
                    chunk = self._normalize_stream_event(event_data)
                    if chunk:
                        yield chunk
            return generate()

        response_data = response.json()
        result = self._normalize_response(response_data)

        # Validate tool calls if requested
        if validate_tool_calls and resolved_tools:
            for choice in result.choices:
                if choice.message.tool_calls:
                    _validate_tool_calls(choice.message.tool_calls, resolved_tools)

        result = apply_structured_output(result, resolved_structured)

        return result

    async def achat_complete(
        self,
        messages: List[Dict[str, Any]],
        stream: Optional[bool] = None,
        tools: Optional[List[Tool]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        parallel_tool_calls: Optional[bool] = None,
        validate_tool_calls: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Union[ChatCompletion, AsyncGenerator[ChatCompletionChunk, None]]:
        """Send an async chat completion request.

        Args:
            messages: List of messages in the conversation. Messages can include
                tool call results with role="tool" and tool_call_id.
            stream: Whether to stream the response. If None, uses the instance's
                streaming setting.
            tools: List of tools the model can call. If None, uses instance tools.
            tool_choice: Controls tool usage. Values:
                - "auto": Model decides whether to call tools (default)
                - "required": Model must call at least one tool
                - "none": Model cannot call tools
                - {"type": "function", "function": {"name": "..."}}: Force specific tool
            parallel_tool_calls: Whether to allow multiple tool calls in one response.
                None uses provider default (usually True). Set False to force single
                tool call per response.
            validate_tool_calls: If True, validate tool call arguments against the
                tool's JSON schema. Raises ToolCallValidationError on validation
                failure. Requires jsonschema package.
            max_tokens: Per-call override for max_tokens. If None, uses instance value.
            temperature: Per-call override for temperature. If None, uses instance value.
            top_p: Per-call override for top_p. If None, uses instance value.

                Note: Anthropic rejects API requests where both ``temperature``
                and ``top_p`` are set (see issue #100). When the resolved
                payload contains both, ``top_p`` is dropped with a
                ``UserWarning`` unless it is Esperanto's default. Per-call values participate in the conflict on
                the same footing as instance values — there is no per-call
                way to disable an instance-level ``temperature``. If you need
                to use ``top_p`` exclusively, construct the model without
                ``temperature`` (or set ``model.temperature = None``) before
                calling chat_complete.

                Claude 5 and newer models reject both parameters, so neither
                is sent to them. A ``UserWarning`` names the dropped values,
                except the default ``temperature=1.0``, which is the model's
                own default.

        Returns:
            Either a ChatCompletion or an AsyncGenerator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)

        should_stream = stream if stream is not None else self.streaming
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
        _warn_if_json_mode(resolved_structured)

        if resolved_structured and resolved_structured.is_schema_mode and should_stream:
            raise ValueError(
                "structured type 'json_schema' is not supported with streaming. "
                "Set stream=False."
            )

        # Resolve per-call overrides
        effective_max_tokens = self._resolve_max_tokens(max_tokens)
        effective_temperature = self._resolve_temperature(temperature)
        effective_top_p = self._resolve_top_p(top_p)

        # Resolve tool configuration
        resolved_tools = self._resolve_tools(tools)
        resolved_tool_choice = self._resolve_tool_choice(tool_choice)
        resolved_parallel = self._resolve_parallel_tool_calls(parallel_tool_calls)

        payload = self._create_request_payload(
            messages,
            should_stream,
            tools=resolved_tools,
            tool_choice=resolved_tool_choice,
            parallel_tool_calls=resolved_parallel,
            resolved_structured=resolved_structured,
            max_tokens=effective_max_tokens,
            temperature=effective_temperature,
            top_p=effective_top_p,
        )

        # Make async HTTP request
        response = await self.async_client.post(
            f"{self.base_url}/messages",
            headers=self._get_headers(),
            json=payload
        )
        self._handle_error(response)

        if should_stream:
            async def generate():
                async for event_data in self._parse_sse_stream_async(response):
                    chunk = self._normalize_stream_event(event_data)
                    if chunk:
                        yield chunk
            return generate()

        response_data = response.json()
        result = self._normalize_response(response_data)

        # Validate tool calls if requested
        if validate_tool_calls and resolved_tools:
            for choice in result.choices:
                if choice.message.tool_calls:
                    _validate_tool_calls(choice.message.tool_calls, resolved_tools)

        result = apply_structured_output(result, resolved_structured)

        return result

    def to_langchain(self) -> "ChatAnthropic":
        """Convert to a LangChain chat model.

        Raises:
            ImportError: If langchain_anthropic is not installed.
        """
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as e:
            raise ImportError(
                "Langchain integration requires langchain_anthropic. "
                "Install with: uv add langchain_anthropic or pip install langchain_anthropic"
            ) from e


        # Ensure model name is set
        model_name = self.get_model_name()
        if not model_name:
            raise ValueError("Model name is required for Langchain integration.")

        # Anthropic does not allow both temperature and top_p to be set
        # Prioritize temperature if both are provided
        kwargs = {
            "model": model_name,
            "max_tokens": self.max_tokens,
            "api_key": self.api_key,
        }

        model_kwargs: Dict[str, Any] = {}
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
        _warn_if_json_mode(resolved_structured)
        if resolved_structured and resolved_structured.is_schema_mode:
            schema_payload = (
                resolved_structured.response_format
                .get("json_schema", {})
                .get("schema")
            )
            if isinstance(schema_payload, dict):
                output_config = {
                    "format": {
                        "type": "json_schema",
                        "schema": schema_payload,
                    }
                }
                # langchain-anthropic >= 1.7 declares output_config as a field
                # and warns when it arrives through model_kwargs.
                if "output_config" in getattr(ChatAnthropic, "model_fields", {}):
                    kwargs["output_config"] = output_config
                else:
                    model_kwargs["output_config"] = output_config
        if model_kwargs:
            kwargs["model_kwargs"] = model_kwargs

        if _rejects_sampling_params(model_name):
            _warn_dropped_sampling_params(
                model_name, self.temperature, self.top_p, stacklevel=2
            )
        elif self.temperature is not None:
            sent_temperature = _clamp_temperature(
                model_name, self.temperature, stacklevel=2
            )
            if self.top_p is not None:
                _warn_dropped_top_p(
                    model_name,
                    sent_temperature,
                    self.top_p,
                    stacklevel=2,
                )
            kwargs["temperature"] = sent_temperature
        elif self.top_p is not None:
            kwargs["top_p"] = self.top_p

        # Forward a custom (Anthropic-compatible) endpoint so the LangChain model
        # doesn't silently reconnect to the official API. esperanto's base_url
        # carries the /v1 suffix (it appends /messages); ChatAnthropic wants the
        # API root, so strip it. Only pass when it differs from the default.
        if self.base_url:
            base_url = self.base_url.rstrip("/").removesuffix("/v1")
            if base_url and base_url != "https://api.anthropic.com":
                kwargs["base_url"] = base_url

        kwargs["timeout"] = self._get_timeout()

        return ChatAnthropic(**kwargs)  # type: ignore[arg-type]
