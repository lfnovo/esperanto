"""Response types for Esperanto."""

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

# Regex pattern to match <think>...</think> blocks (including multiline)
_THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def unclosed_reasoning(text: str) -> Optional[str]:
    """Reasoning of a response that ended before ``</think>``, or None.

    Only counts at the start of the text: later on, the tag can be part of the
    answer.
    """
    text = text.lstrip()
    if text.startswith("<think>") and "</think>" not in text:
        return text[len("<think>") :]
    return None


# =============================================================================
# Tool-related types
# =============================================================================


class FunctionCall(BaseModel):
    """A function call within a tool call."""

    name: str = Field(default="", description="Name of the function to call")
    arguments: str = Field(default="", description="JSON-encoded arguments for the function")

    model_config = ConfigDict(frozen=True)


class ToolCall(BaseModel):
    """A tool call from the model."""

    id: str = Field(default="", description="Unique identifier for this tool call")
    type: str = Field(default="function", description="Type of tool call")
    function: FunctionCall = Field(description="The function call details")
    index: Optional[int] = Field(
        default=None, description="Index for streaming tool calls"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Provider-specific data. Keep it when replaying the call in history.",
    )

    model_config = ConfigDict(frozen=True)


class ToolFunction(BaseModel):
    """Definition of a function that can be called as a tool."""

    name: str = Field(description="Name of the function")
    description: str = Field(description="Description of what the function does")
    parameters: Dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}},
        description="JSON Schema for function parameters",
    )
    strict: Optional[bool] = Field(
        default=None, description="Enable strict mode (OpenAI-specific)"
    )

    model_config = ConfigDict(frozen=True)


class Tool(BaseModel):
    """A tool definition to send to the model."""

    type: str = Field(default="function", description="Type of tool")
    function: ToolFunction = Field(description="The function definition")

    model_config = ConfigDict(frozen=True)


# =============================================================================
# Helper functions
# =============================================================================


def to_dict(obj: Any) -> Dict[str, Any]:
    """Convert an object to a dictionary."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    elif hasattr(obj, "__dict__"):
        return {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}
    elif isinstance(obj, dict):
        return obj
    return {"content": str(obj)}


class Usage(BaseModel):
    """Usage statistics for a completion."""

    prompt_tokens: int = Field(description="Number of tokens in the prompt", ge=0)
    completion_tokens: int = Field(
        description="Number of tokens in the completion", ge=0
    )
    total_tokens: int = Field(description="Total number of tokens used", ge=0)

    model_config = ConfigDict(frozen=True)


class Message(BaseModel):
    """A message in a chat completion."""

    content: Optional[str] = Field(
        default=None, description="The content of the message"
    )
    role: Optional[str] = Field(
        default=None,
        description="The role of the message sender (e.g., 'system', 'user', 'assistant')",
    )
    function_call: Optional[Dict[str, Any]] = Field(
        default=None,
        deprecated="Message.function_call will be removed in 3.0. Use tool_calls instead.",
        description="Legacy function call. Use tool_calls instead.",
    )
    tool_calls: Optional[List[ToolCall]] = Field(
        default=None, description="Tool calls if the message contains tool invocations"
    )
    structured: Optional[Any] = Field(
        default=None,
        description="Parsed structured output when schema-driven mode is enabled.",
    )

    def __getitem__(self, key: str) -> Any:
        """Enable dict-like access for backward compatibility."""
        return getattr(self, key)

    @property
    def thinking(self) -> Optional[str]:
        """Extract content inside <think> tags (reasoning trace).

        Returns the concatenated content of all <think>...</think> blocks
        in the message. If the message starts with <think> and never closes
        it, everything after the tag is reasoning. Returns None if no thinking
        tags are present or if all thinking blocks are empty.

        This is useful for models like Qwen3, DeepSeek R1, and others that
        include chain-of-thought reasoning in their responses.
        """
        if not self.content:
            return None
        unclosed = self._unclosed_reasoning()
        if unclosed is not None:
            return unclosed.strip() or None
        matches = _THINK_PATTERN.findall(self.content)
        if not matches:
            return None
        # Concatenate all thinking blocks, stripping whitespace
        non_empty = [match.strip() for match in matches if match.strip()]
        if not non_empty:
            return None
        return "\n\n".join(non_empty)

    @property
    def cleaned_content(self) -> str:
        """Get content with <think> tags removed (actual response).

        Returns the message content with all <think>...</think> blocks
        removed. If there are no thinking tags, returns the original content.
        If the message starts with <think> and never closes it, the response
        ended before the answer, so returns an empty string.

        This is useful for getting the actual response from models that
        include chain-of-thought reasoning in their responses.
        """
        if not self.content or self._unclosed_reasoning() is not None:
            return ""
        # Remove all <think>...</think> blocks and clean up whitespace
        cleaned = _THINK_PATTERN.sub("", self.content)
        # Clean up extra whitespace/newlines left behind
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _unclosed_reasoning(self) -> Optional[str]:
        return unclosed_reasoning(self.content or "")

    @model_validator(mode="before")
    @classmethod
    def normalize_message_data(cls, data: Any) -> Any:
        """Normalize message data including tool_calls and content."""
        if not isinstance(data, dict):
            data = to_dict(data)

        # Coerce non-string content with str(). 2.x keeps this for compatibility;
        # #417 tracks strict validation for 3.0.
        if "content" in data and data["content"] is not None:
            try:
                data["content"] = str(data["content"])
            except Exception:
                pass

        # If a separate 'thinking' field is provided (e.g., from Ollama thinking models),
        # merge it into content using <think> tags so that Message.thinking and
        # Message.cleaned_content properties work consistently across all providers.
        thinking = data.pop("thinking", None)
        if thinking:
            content = data.get("content") or ""
            if content:
                data["content"] = f"<think>{thinking}</think>\n\n{content}"
            else:
                data["content"] = f"<think>{thinking}</think>"

        # Convert dict tool_calls to ToolCall objects for backward compatibility
        if "tool_calls" in data and data["tool_calls"]:
            normalized = []
            for tc in data["tool_calls"]:
                if isinstance(tc, ToolCall):
                    normalized.append(tc)
                elif isinstance(tc, dict):
                    # Handle nested function dict
                    if "function" in tc and isinstance(tc["function"], dict):
                        func_data = tc["function"]
                        tc = {
                            **tc,
                            "function": FunctionCall(
                                name=func_data.get("name", ""),
                                arguments=func_data.get("arguments", "{}"),
                            ),
                        }
                    normalized.append(ToolCall(**tc))
            data["tool_calls"] = normalized

        return data

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        from_attributes=True,
    )


class DeltaMessage(Message):
    """A delta message in a streaming chat completion.

    A ``<think>`` block may span many deltas, so one delta can hold reasoning
    without holding both tags. A provider that receives reasoning in a separate
    field builds the delta with ``_from_parts()``, so ``thinking`` and
    ``cleaned_content`` do not depend on finding the tags. The separation is not
    a field, so ``model_dump()`` carries only ``content``: after a round trip,
    split the joined content instead of each delta.
    """

    _thinking: Optional[str] = PrivateAttr(default=None)
    _answer: Optional[str] = PrivateAttr(default=None)

    @classmethod
    def _from_parts(
        cls, *, thinking: Optional[str], answer: str, **fields: Any
    ) -> "DeltaMessage":
        """Build a delta whose reasoning and answer are already separated."""
        delta = cls(**fields)
        delta._thinking = thinking or None
        delta._answer = answer
        return delta

    @property
    def thinking(self) -> Optional[str]:
        """Reasoning in this delta, or None.

        When the provider sends reasoning in a separate field, this is the piece
        exactly as it was sent, so the pieces can be joined. Reasoning that the
        model also wrote in ``<think>`` tags inside the answer comes after it.
        """
        if self._answer is not None:
            # The model may also write the tags itself, inside the answer.
            in_answer = DeltaMessage(content=self._answer).thinking
            if self._thinking and in_answer:
                return f"{self._thinking}\n\n{in_answer}"
            return self._thinking or in_answer
        return super().thinking

    @property
    def cleaned_content(self) -> str:
        """This delta's content without reasoning, stripped of outer whitespace.

        To get the whole answer, join the ``content`` of every delta and read
        ``Message(content=joined).cleaned_content``.
        """
        if self._answer is not None:
            return DeltaMessage(content=self._answer).cleaned_content
        return super().cleaned_content

    def _unclosed_reasoning(self) -> Optional[str]:
        # The closing tag may come in a later delta, and an answer may mention
        # the tag at the start of a delta. Only the joined content can tell.
        return None


class Choice(BaseModel):
    """A single choice in a chat completion."""

    index: int = Field(description="Index of this choice", ge=0)
    message: Message = Field(description="The message content for this choice")
    finish_reason: Optional[str] = Field(
        default=None,
        description="Reason why the model stopped generating (e.g., 'stop', 'length')",
    )

    @model_validator(mode="before")
    @classmethod
    def ensure_message_type(cls, data: Any) -> Any:
        """Ensure message is the correct type."""
        if not isinstance(data, dict):
            data = to_dict(data)
        if "message" in data:
            if not isinstance(data["message"], Message):
                data["message"] = Message(**to_dict(data["message"]))
        if data.get("finish_reason") is not None:
            try:
                data["finish_reason"] = str(data["finish_reason"])
            except Exception:
                data["finish_reason"] = "stop"
        return data

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        from_attributes=True,
    )


class StreamChoice(BaseModel):
    """A single choice in a streaming chat completion."""

    index: int = Field(description="Index of this choice", ge=0)
    delta: DeltaMessage = Field(description="The delta content for this choice")
    finish_reason: Optional[str] = Field(
        default=None,
        description="Reason why the model stopped generating (e.g., 'stop', 'length')",
    )

    @model_validator(mode="before")
    @classmethod
    def ensure_delta_type(cls, data: Any) -> Any:
        """Ensure delta is the correct type."""
        if not isinstance(data, dict):
            data = to_dict(data)
        if "delta" in data:
            if not isinstance(data["delta"], DeltaMessage):
                data["delta"] = DeltaMessage(**to_dict(data["delta"]))
        if data.get("finish_reason") is not None:
            try:
                data["finish_reason"] = str(data["finish_reason"])
            except Exception:
                data["finish_reason"] = None
        return data

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        from_attributes=True,
    )


class ChatCompletion(BaseModel):
    """A chat completion response."""

    id: str = Field(description="Unique identifier for this chat completion")
    choices: List[Choice] = Field(description="List of completion choices")
    model: str = Field(description="The model used for completion")
    provider: str = Field(description="The provider of the model")
    created: Optional[int] = Field(
        default=None,
        description="Unix timestamp of when this completion was created",
        ge=0,
    )
    usage: Optional[Usage] = Field(
        default=None, description="Usage statistics for this completion"
    )
    object: str = Field(
        default="chat.completion", description="Object type, always 'chat.completion'"
    )

    @property
    def content(self) -> str:
        """Get the content of the first choice's message."""
        if not self.choices or not self.choices[0].message:
            return ""
        return self.choices[0].message.content or ""

    @property
    def structured(self) -> Optional[Any]:
        """Get the parsed structured output of the first choice's message.

        Mirrors ``content``: the parsed object lives on each choice's message
        (populated in schema-driven mode), and this surfaces the first choice's
        value for ergonomic access. Returns ``None`` when there are no choices
        or the message has no structured output.
        """
        if not self.choices or not self.choices[0].message:
            return None
        return self.choices[0].message.structured

    @model_validator(mode="before")
    @classmethod
    def ensure_choice_types(cls, data: Any) -> Any:
        """Ensure choices are the correct type."""
        if not isinstance(data, dict):
            data = to_dict(data)
        if "choices" in data:
            data["choices"] = [
                (
                    Choice(**to_dict(choice))
                    if not isinstance(choice, Choice)
                    else choice
                )
                for choice in data["choices"]
            ]
        return data

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        from_attributes=True,
    )


class ChatCompletionChunk(BaseModel):
    """A chunk of a streaming chat completion."""

    id: str = Field(description="Unique identifier for this chat completion chunk")
    choices: List[StreamChoice] = Field(
        description="List of completion choices in this chunk"
    )
    model: str = Field(description="The model used for completion")
    created: int = Field(
        description="Unix timestamp of when this chunk was created", ge=0
    )
    object: str = Field(
        default="chat.completion.chunk",
        description="Object type, always 'chat.completion.chunk'",
    )

    @model_validator(mode="before")
    @classmethod
    def ensure_choice_types(cls, data: Any) -> Any:
        """Ensure choices are the correct type."""
        if not isinstance(data, dict):
            data = to_dict(data)
        if "choices" in data:
            data["choices"] = [
                (
                    StreamChoice(**to_dict(choice))
                    if not isinstance(choice, StreamChoice)
                    else choice
                )
                for choice in data["choices"]
            ]
        return data

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        from_attributes=True,
    )
