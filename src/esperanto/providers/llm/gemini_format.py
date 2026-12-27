"""Shared Gemini wire format for Google and Vertex language models."""

import json
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Union

from esperanto.common_types import (
    ChatCompletion,
    ChatCompletionChunk,
    Choice,
    DeltaMessage,
    FunctionCall,
    Message,
    StreamChoice,
    Tool,
    ToolCall,
    Usage,
)
from esperanto.common_types.response import to_dict
from esperanto.providers.llm.base import LanguageModel
from esperanto.providers.llm.structured_output import ResolvedStructuredOutput

_FINISH_REASONS = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "IMAGE_PROHIBITED_CONTENT": "content_filter",
    "IMAGE_RECITATION": "content_filter",
}

# Gemini 3 and later answer 400 when the first functionCall of a step has no
# thoughtSignature. gemini-2.5-flash and gemini-2.5-pro are covered because the
# Gemini API routes them to 3.x models. Google documents this value for calls
# that never had one:
# https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures
_SKIP_SIGNATURE = "skip_thought_signature_validator"
_NO_SIGNATURE_CHECK = re.compile(r"gemini-(1\.|2\.0|2\.5-flash-lite)|gemma")


def thought_signature(call: Dict[str, Any]) -> Optional[str]:
    """Return the signature kept in a replayed call, or None when it has none."""
    metadata = call.get("metadata")
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise ValueError("Tool call metadata must be a dict")
    signature = metadata.get("thought_signature")
    if signature is not None and not isinstance(signature, str):
        raise ValueError("Tool call metadata['thought_signature'] must be a string")
    return signature or None


def _finish_reason(reason: str, has_calls: bool) -> str:
    if has_calls and reason.upper() == "STOP":
        return "tool_calls"
    return _FINISH_REASONS.get(reason.upper(), reason.lower())


def _read_parts(
    candidate: Dict[str, Any], *, streaming: bool, first_index: int = 0
) -> tuple[Optional[str], List[ToolCall]]:
    """Decode text and calls consistently for whole responses and deltas.

    Parts marked ``"thought": true`` carry thought summaries, not the answer,
    so they never reach ``content``. In a stream, ``first_index`` is the number
    of calls already sent, so that calls in separate chunks keep separate indexes.
    """
    text = []
    calls: List[ToolCall] = []
    parts = (candidate.get("content") or {}).get("parts") or []
    for part in parts:
        if "text" in part:
            if not part.get("thought"):
                text.append(part["text"])
        elif "functionCall" in part:
            call = part["functionCall"]
            args = call.get("args", {})
            signature = part.get("thoughtSignature")
            calls.append(
                ToolCall(
                    index=first_index + len(calls) if streaming else None,
                    id=f"call_{uuid.uuid4().hex[:12]}",
                    function=FunctionCall(
                        name=call.get("name", ""),
                        arguments=json.dumps(args)
                        if isinstance(args, dict)
                        else str(args),
                    ),
                    metadata={"thought_signature": signature} if signature else None,
                )
            )
    return "".join(text) if text else None, calls


class GeminiFormatMixin(LanguageModel):
    """Map Gemini messages and responses independently of auth and transport."""

    _READS_TOOL_CALL_METADATA = True

    def _checks_signatures(self) -> bool:
        """Whether the model rejects a function call without a signature."""
        return not _NO_SIGNATURE_CHECK.search(self.get_model_name().lower())

    def _format_messages(self, messages: List[Dict[str, Any]]) -> tuple:
        """Return (formatted_messages, system_instruction) tuple.

        Converts messages to Gemini format, including handling:
        - System messages (extracted as system_instruction)
        - Tool result messages (converted to functionResponse parts, in one message
          when consecutive)
        - Assistant messages with tool_calls (converted to functionCall format)

        Args:
            messages: List of messages in Esperanto/OpenAI format.

        Returns:
            Tuple of (formatted_messages, system_instruction) for Gemini API.
        """
        formatted: List[Dict[str, Any]] = []
        previous_role: Optional[str] = None
        instructions: List[str] = []
        call_names: Dict[str, str] = {}
        call_order: Dict[str, tuple[float, int]] = {}
        results: List[tuple[tuple[float, int], Dict[str, Any]]] = []
        part: Dict[str, Any]

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content")

            if role == "system":
                if content is not None:
                    if not isinstance(content, str):
                        raise ValueError("Gemini system messages require text content")
                    instructions.append(content)

            elif role == "tool":
                # Convert tool result to Gemini's functionResponse format
                tool_call_id = msg.get("tool_call_id", "")
                # Try to parse content as JSON, otherwise use as string
                try:
                    response_content = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    response_content = content
                if not isinstance(response_content, dict):
                    response_content = {"result": response_content}

                part = {
                    "functionResponse": {
                        "name": call_names.get(tool_call_id)
                        or msg.get("name")
                        or tool_call_id,
                        "response": response_content,
                    }
                }
                # Vertex requires the results of parallel calls in one message, and
                # in the order of the calls. The request carries no call id, so two
                # results of the same function would be swapped without an error.
                if previous_role != "tool":
                    results = []
                    formatted.append({"role": "user", "parts": []})
                results.append((call_order.get(tool_call_id, (float("inf"), 0)), part))
                results.sort(key=lambda item: item[0])
                formatted[-1]["parts"] = [item for _, item in results]

            elif role == "assistant" and msg.get("tool_calls"):
                # Convert assistant tool_calls to Gemini's functionCall format
                parts: List[Dict[str, Any]] = []

                # Add text content if present
                if content:
                    parts.append({"text": content})

                # Add functionCall parts for each tool call
                for position, tc in enumerate(msg["tool_calls"]):
                    call = to_dict(tc)
                    function = to_dict(call.get("function", {}))
                    func_name = function.get("name", "")
                    func_args = function.get("arguments", "{}")
                    if call.get("id") and func_name:
                        call_names[call["id"]] = func_name
                        call_order[call["id"]] = (len(formatted), position)

                    # Parse arguments JSON to dict (Gemini expects dict, not JSON string)
                    try:
                        args_dict = (
                            json.loads(func_args)
                            if isinstance(func_args, str)
                            else func_args
                        )
                    except json.JSONDecodeError:
                        args_dict = {}

                    part = {
                        "functionCall": {"name": func_name, "args": args_dict}
                    }
                    signature = thought_signature(call)
                    if signature is None and position == 0 and self._checks_signatures():
                        signature = _SKIP_SIGNATURE
                    if signature:
                        part["thoughtSignature"] = signature
                    parts.append(part)

                formatted.append({"role": "model", "parts": parts})

            elif role == "user":
                formatted.append({"role": "user", "parts": [{"text": content or ""}]})

            elif role == "assistant":
                formatted.append({"role": "model", "parts": [{"text": content or ""}]})

            else:
                raise ValueError(f"Unsupported Gemini message role: {role!r}")

            if role != "system":  # sent apart, so it does not split the results
                previous_role = role

        system_instruction = (
            {"parts": [{"text": "\n\n".join(instructions)}]} if instructions else None
        )
        return formatted, system_instruction

    def _create_generation_config(
        self,
        resolved_structured: Optional[ResolvedStructuredOutput] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Create generation config for Gemini."""
        config: Dict[str, Any] = {}

        effective_temperature = (
            temperature if temperature is not None else self.temperature
        )
        effective_top_p = top_p if top_p is not None else self.top_p
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens

        if effective_temperature is not None:
            config["temperature"] = float(effective_temperature)

        if effective_top_p is not None:
            config["topP"] = float(effective_top_p)

        if effective_max_tokens:
            config["maxOutputTokens"] = int(effective_max_tokens)

        if resolved_structured:
            config["responseMimeType"] = "application/json"
            if resolved_structured.is_schema_mode:
                schema_payload = resolved_structured.response_format.get(
                    "json_schema", {}
                ).get("schema")
                if isinstance(schema_payload, dict):
                    config["responseJsonSchema"] = schema_payload

        return config

    def _convert_tools_to_gemini(
        self, tools: Optional[List[Tool]]
    ) -> Optional[List[Dict[str, Any]]]:
        """Convert Esperanto tools to Gemini format.

        Gemini uses a different structure with function_declarations
        wrapped in a tools array.

        Args:
            tools: List of Esperanto Tool objects.

        Returns:
            List of tools in Gemini API format, or None if no tools provided.
        """
        if not tools:
            return None
        return [
            {
                "function_declarations": [
                    {
                        "name": tool.function.name,
                        "description": tool.function.description,
                        "parameters": tool.function.parameters,
                    }
                    for tool in tools
                ]
            }
        ]

    def _convert_tool_choice_to_gemini(
        self, tool_choice: Optional[Union[str, Dict[str, Any]]]
    ) -> Optional[Dict[str, Any]]:
        """Convert tool_choice to Gemini format.

        Args:
            tool_choice: The tool choice setting (Esperanto/OpenAI format).

        Returns:
            Tool config in Gemini format, or None if not configured.
        """
        if tool_choice is None:
            return None
        if tool_choice == "auto":
            return {"function_calling_config": {"mode": "AUTO"}}
        if tool_choice == "required":
            return {"function_calling_config": {"mode": "ANY"}}
        if tool_choice == "none":
            return {"function_calling_config": {"mode": "NONE"}}
        if isinstance(tool_choice, dict):
            # Handle specific tool: {"type": "function", "function": {"name": "..."}}
            func_info = tool_choice.get("function", {})
            tool_name = func_info.get("name")
            if tool_name:
                return {
                    "function_calling_config": {
                        "mode": "ANY",
                        "allowed_function_names": [tool_name],
                    }
                }
        return None

    def _candidate(
        self, data: Dict[str, Any], *, streaming: bool
    ) -> Optional[Dict[str, Any]]:
        candidates = data.get("candidates")
        if candidates:
            return candidates[0]
        reason = (data.get("promptFeedback") or {}).get("blockReason")
        if reason:
            raise RuntimeError(f"{self.provider} blocked the prompt: {reason}")
        if streaming and "usageMetadata" in data:
            return None
        raise RuntimeError(f"{self.provider} returned no candidates")

    def _normalize_response(self, response_data: Dict[str, Any]) -> ChatCompletion:
        candidate = self._candidate(response_data, streaming=False)
        assert candidate is not None
        text_content, tool_calls = _read_parts(candidate, streaming=False)
        finish_reason = _finish_reason(
            candidate.get("finishReason") or "STOP", bool(tool_calls)
        )

        usage_metadata = response_data.get("usageMetadata") or {}
        prompt_tokens = usage_metadata.get("promptTokenCount")
        if prompt_tokens is None:
            prompt_tokens = 0
        candidates_tokens = usage_metadata.get("candidatesTokenCount")
        if candidates_tokens is None:
            candidates_tokens = 0
        thoughts_tokens = usage_metadata.get("thoughtsTokenCount")
        # Adding thinking tokens must not hide a negative candidates count from Usage.
        if (
            type(candidates_tokens) is int
            and candidates_tokens >= 0
            and type(thoughts_tokens) is int
            and thoughts_tokens > 0
        ):
            completion_tokens = candidates_tokens + thoughts_tokens
        else:
            completion_tokens = candidates_tokens
        total_tokens = usage_metadata.get("totalTokenCount")
        if total_tokens is None:
            total_tokens = 0

        return ChatCompletion(
            id=str(uuid.uuid4()),
            choices=[
                Choice(
                    index=0,
                    message=Message(
                        role="assistant",
                        content=text_content,
                        tool_calls=tool_calls if tool_calls else None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            created=int(time.time()),
            model=self.get_model_name(),
            provider=self.provider,
            usage=Usage(
                completion_tokens=completion_tokens,
                prompt_tokens=prompt_tokens,
                total_tokens=total_tokens,
            ),
        )

    def _stream_normalizer(self) -> Callable[[Dict[str, Any]], Optional[ChatCompletionChunk]]:
        """Return a per-stream normalizer.

        It counts the tool calls seen, so the final chunk reports ``tool_calls``
        and each call gets its own index, and stamps every chunk with one id: the response's
        ``responseId`` when the API sends it before the first chunk, otherwise
        one generated id. The id never changes once a chunk has been emitted.
        """
        seen_tools = 0
        generated_id = str(uuid.uuid4())
        stream_id: Optional[str] = None

        def normalize(chunk_data: Dict[str, Any]) -> Optional[ChatCompletionChunk]:
            nonlocal seen_tools, stream_id
            chunk_id = stream_id or chunk_data.get("responseId") or generated_id
            chunk = self._normalize_chunk(chunk_data, seen_tools=seen_tools, stream_id=chunk_id)
            if chunk is not None:
                stream_id = chunk_id
                seen_tools += len(chunk.choices[0].delta.tool_calls or [])
            return chunk

        return normalize

    def _normalize_chunk(
        self,
        chunk_data: Dict[str, Any],
        *,
        seen_tools: int = 0,
        stream_id: Optional[str] = None,
    ) -> Optional[ChatCompletionChunk]:
        candidate = self._candidate(chunk_data, streaming=True)
        if candidate is None:
            return None
        text_content, tool_calls_data = _read_parts(
            candidate, streaming=True, first_index=seen_tools
        )
        reason = candidate.get("finishReason")
        if not reason and text_content is None and not tool_calls_data:
            return None
        finish_reason = (
            _finish_reason(reason, bool(seen_tools or tool_calls_data))
            if reason
            else None
        )

        return ChatCompletionChunk(
            id=stream_id or str(uuid.uuid4()),
            choices=[
                StreamChoice(
                    index=0,
                    delta=DeltaMessage(
                        role="assistant",
                        content=text_content,
                        tool_calls=tool_calls_data if tool_calls_data else None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            model=self.get_model_name(),
            created=int(time.time()),
        )
