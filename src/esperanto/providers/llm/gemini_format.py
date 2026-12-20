"""Shared Gemini wire format for Google and Vertex language models."""

import json
import time
import uuid
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Union

import httpx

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
from esperanto.providers.llm.base import LanguageModel
from esperanto.providers.llm.structured_output import ResolvedStructuredOutput


class GeminiFormatMixin(LanguageModel):
    """Map Gemini messages and responses independently of auth and transport."""

    def _format_messages(self, messages: List[Dict[str, Any]]) -> tuple:
        """Return (formatted_messages, system_instruction) tuple.

        Converts messages to Gemini format, including handling:
        - System messages (extracted as system_instruction)
        - Tool result messages (converted to functionResponse format)
        - Assistant messages with tool_calls (converted to functionCall format)

        Args:
            messages: List of messages in Esperanto/OpenAI format.

        Returns:
            Tuple of (formatted_messages, system_instruction) for Gemini API.
        """
        formatted = []
        system_instruction = None

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content")

            if role == "system":
                # Only the first system message is used
                if system_instruction is None:
                    system_instruction = {"parts": [{"text": content}]}

            elif role == "tool":
                # Convert tool result to Gemini's functionResponse format
                tool_call_id = msg.get("tool_call_id", "")
                # Try to parse content as JSON, otherwise use as string
                try:
                    response_content = json.loads(content) if content else {}
                except (json.JSONDecodeError, TypeError):
                    response_content = {"result": content}

                formatted.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": tool_call_id,  # Gemini uses name, we use the tool_call_id
                                    "response": response_content,
                                }
                            }
                        ],
                    }
                )

            elif role == "assistant" and msg.get("tool_calls"):
                # Convert assistant tool_calls to Gemini's functionCall format
                parts: List[Dict[str, Any]] = []

                # Add text content if present
                if content:
                    parts.append({"text": content})

                # Add functionCall parts for each tool call
                for tc in msg["tool_calls"]:
                    # Handle both dict and ToolCall objects
                    if isinstance(tc, dict):
                        func_info = tc.get("function", {})
                        func_name = func_info.get("name", "")
                        func_args = func_info.get("arguments", "{}")
                    else:
                        # ToolCall object
                        func_name = tc.function.name
                        func_args = tc.function.arguments

                    # Parse arguments JSON to dict (Gemini expects dict, not JSON string)
                    try:
                        args_dict = (
                            json.loads(func_args)
                            if isinstance(func_args, str)
                            else func_args
                        )
                    except json.JSONDecodeError:
                        args_dict = {}

                    parts.append(
                        {
                            "functionCall": {
                                "name": func_name,
                                "args": args_dict,
                            }
                        }
                    )

                formatted.append({"role": "model", "parts": parts})

            elif role == "user":
                formatted.append({"role": "user", "parts": [{"text": content or ""}]})

            elif role == "assistant":
                formatted.append({"role": "model", "parts": [{"text": content or ""}]})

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

    def _parse_sse_stream(
        self, response: httpx.Response
    ) -> Generator[Dict[str, Any], None, None]:
        """Parse Server-Sent Events stream from Gemini chat completions."""
        for chunk in response.iter_text():
            for line in chunk.split("\n"):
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

    async def _parse_sse_stream_async(
        self, response: httpx.Response
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Parse Server-Sent Events stream from Gemini chat completions asynchronously."""
        async for chunk in response.aiter_text():
            for line in chunk.split("\n"):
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

    def _normalize_response(self, response_data: Dict[str, Any]) -> ChatCompletion:
        """Normalize Gemini response to our format.

        Handles both text content and functionCall parts from Gemini responses.
        """
        candidate = response_data["candidates"][0]
        content = candidate.get("content", {})
        parts = content.get("parts", [])

        # Extract text content and tool calls from parts
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []

        for part in parts:
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                # Convert Gemini functionCall to Esperanto ToolCall
                fc = part["functionCall"]
                func_args = fc.get("args", {})
                # Convert args dict to JSON string (Esperanto uses JSON string)
                arguments_str = (
                    json.dumps(func_args)
                    if isinstance(func_args, dict)
                    else str(func_args)
                )

                tool_calls.append(
                    ToolCall(
                        id=f"call_{uuid.uuid4().hex[:12]}",  # Gemini doesn't provide ID
                        type="function",
                        function=FunctionCall(
                            name=fc.get("name", ""),
                            arguments=arguments_str,
                        ),
                    )
                )

        # Combine text parts
        text_content = "".join(text_parts) if text_parts else None

        # Map Gemini finishReason to standard finish_reason
        finish_reason = "stop"
        if "finishReason" in candidate:
            gemini_reason = candidate["finishReason"].upper()
            if gemini_reason == "STOP":
                finish_reason = "stop"
            elif gemini_reason == "MAX_TOKENS":
                finish_reason = "length"
            elif gemini_reason in ("SAFETY", "RECITATION", "OTHER"):
                finish_reason = "stop"
            else:
                finish_reason = gemini_reason.lower()

        # If we have tool calls, set finish_reason appropriately
        if tool_calls:
            finish_reason = "tool_calls"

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
                completion_tokens=response_data.get("usageMetadata", {}).get(
                    "candidatesTokenCount", 0
                ),
                prompt_tokens=response_data.get("usageMetadata", {}).get(
                    "promptTokenCount", 0
                ),
                total_tokens=response_data.get("usageMetadata", {}).get(
                    "totalTokenCount", 0
                ),
            ),
        )

    def _normalize_chunk(
        self, chunk_data: Dict[str, Any]
    ) -> Optional[ChatCompletionChunk]:
        """Normalize Gemini stream chunk to our format.

        Handles both text content and functionCall parts in streaming responses.
        """
        if "candidates" not in chunk_data or not chunk_data["candidates"]:
            return None

        candidate = chunk_data["candidates"][0]
        if "content" not in candidate or "parts" not in candidate["content"]:
            return None

        parts = candidate["content"]["parts"]

        # Extract text and tool calls from parts
        text_parts: List[str] = []
        tool_calls_data: List[ToolCall] = []

        for idx, part in enumerate(parts):
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                func_args = fc.get("args", {})
                arguments_str = (
                    json.dumps(func_args)
                    if isinstance(func_args, dict)
                    else str(func_args)
                )

                tool_calls_data.append(
                    ToolCall(
                        index=idx,
                        id=f"call_{uuid.uuid4().hex[:12]}",
                        type="function",
                        function=FunctionCall(
                            name=fc.get("name", ""),
                            arguments=arguments_str,
                        ),
                    )
                )

        text_content = "".join(text_parts) if text_parts else None

        # Determine finish_reason
        finish_reason = None
        if "finishReason" in candidate:
            gemini_reason = candidate["finishReason"].upper()
            if gemini_reason == "STOP":
                finish_reason = "stop"
            elif gemini_reason == "MAX_TOKENS":
                finish_reason = "length"
            else:
                finish_reason = gemini_reason.lower()

            # If we had tool calls, set finish_reason to tool_calls
            if tool_calls_data:
                finish_reason = "tool_calls"

        return ChatCompletionChunk(
            id=str(uuid.uuid4()),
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
