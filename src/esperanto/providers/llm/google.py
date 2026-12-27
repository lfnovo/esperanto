"""Google GenAI language model provider."""

import os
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
    Model,
    Tool,
)
from esperanto.common_types.validation import (
    validate_tool_calls as _validate_tool_calls,
)
from esperanto.providers.llm.gemini_format import GeminiFormatMixin
from esperanto.providers.llm.structured_output import (
    apply_structured_output,
    resolve_structured_output,
)

if TYPE_CHECKING:
    pass  # Removed unused import


class GoogleLanguageModel(GeminiFormatMixin):
    """Google GenAI language model implementation."""

    # Preserve the original private converter names during migration.
    _convert_tools_to_google = GeminiFormatMixin._convert_tools_to_gemini
    _convert_tool_choice_to_google = GeminiFormatMixin._convert_tool_choice_to_gemini

    def __post_init__(self):
        """Initialize HTTP clients."""
        super().__post_init__()

        # Get API key
        self.api_key = (
            self.api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Google API key not found. Please set GOOGLE_API_KEY environment variable."
            )

        # Set base URL
        # An explicit base_url is the full prefix (version included);
        # GEMINI_API_BASE_URL is a host and gets /v1beta appended.
        if self.base_url:
            self.base_url = self.base_url.rstrip("/")
        else:
            base_host = (os.getenv("GEMINI_API_BASE_URL") or "https://generativelanguage.googleapis.com").rstrip("/")
            self.base_url = f"{base_host}/v1beta"

        # Initialize HTTP clients with configurable timeout
        self._create_http_clients()
        
        self._langchain_model = None

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for Google API requests."""
        return {
            "Content-Type": "application/json",
        }

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle HTTP error responses."""
        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Google API error: {error_message}")

    def _get_models(self) -> List[Model]:
        """List all available models for this provider."""
        try:
            response = self.client.get(
                f"{self.base_url}/models?key={self.api_key}&pageSize=1000",
                headers=self._get_headers()
            )
            self._handle_error(response)
            
            models_data = response.json()
            return [
                Model(
                    id=model["name"].split("/")[-1],
                    owned_by="Google",
                    context_window=model.get("inputTokenLimit"),
                )
                for model in models_data.get("models", [])
                if "generateContent" in model.get("supportedGenerationMethods", [])
            ]
        except Exception:
            # Fallback to known models if API call fails
            return [
                Model(id="gemini-2.5-flash", owned_by="Google", context_window=1000000),
                Model(id="gemini-2.5-pro", owned_by="Google", context_window=1000000),
            ]

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return "google"

    def _get_default_model(self) -> str:
        """Get the default model name.

        Returns:
            str: The default model name.
        """
        return "gemini-2.5-flash"

    def to_langchain(self):
        """Convert to a LangChain chat model.

        Returns:
            BaseChatModel: A LangChain chat model instance specific to the provider.

        Raises:
            ImportError: If langchain_google_genai is not installed.
        """
        try:
            from langchain_core.language_models.chat_models import (  # noqa: F401  # availability check
                BaseChatModel,
            )
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as e:
            raise ImportError(
                "Langchain integration requires langchain_google_genai. "
                "Install with: uv add langchain_google_genai or pip install langchain_google_genai"
            ) from e    

        if not self._langchain_model:
            # Ensure model name is a string
            model_name = self.get_model_name()
            if not model_name:
                raise ValueError("Model name must be set to use Langchain integration.")

            kwargs: Dict[str, Any] = {
                "model": model_name,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "google_api_key": self.api_key,
                "timeout": self._get_timeout(),
                # Always explicit: without it the SDK reads
                # GOOGLE_GEMINI_BASE_URL, and it inserts its own version
                # (v1beta) unless given an empty one. This way it requests
                # {base_url}/models/..., the same URL chat_complete() uses.
                "base_url": self.base_url,
                "api_version": "",
            }
            resolved_structured = resolve_structured_output(
                self.structured,
                allow_string_json_alias=True,
            )
            if resolved_structured:
                kwargs["response_mime_type"] = "application/json"
                if resolved_structured.is_schema_mode:
                    schema_payload = (
                        resolved_structured.response_format
                        .get("json_schema", {})
                        .get("schema")
                    )
                    if isinstance(schema_payload, dict):
                        kwargs["response_schema"] = schema_payload

            self._langchain_model = ChatGoogleGenerativeAI(**kwargs)
        return self._langchain_model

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
                Note: Google/Gemini doesn't have a direct parallel_tool_calls parameter,
                this is included for interface consistency but may not affect behavior.
            validate_tool_calls: If True, validate tool call arguments against the
                tool's JSON schema. Raises ToolCallValidationError on validation
                failure. Requires jsonschema package.
            max_tokens: Per-call override for max_tokens. If None, uses instance value.
            temperature: Per-call override for temperature. If None, uses instance value.
            top_p: Per-call override for top_p. If None, uses instance value.

        Returns:
            Either a ChatCompletion or a Generator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)
        messages = self._normalize_tool_calls(messages)

        should_stream = stream if stream is not None else self.streaming
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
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
        # Note: parallel_tool_calls is resolved but Google doesn't support it directly
        _ = self._resolve_parallel_tool_calls(parallel_tool_calls)

        formatted_messages, system_instruction = self._format_messages(messages)

        # Prepare request payload
        payload: Dict[str, Any] = {
            "contents": formatted_messages,
            "generationConfig": self._create_generation_config(
                resolved_structured=resolved_structured,
                max_tokens=effective_max_tokens,
                temperature=effective_temperature,
                top_p=effective_top_p,
            ),
        }

        if system_instruction:
            payload["system_instruction"] = system_instruction

        # Add tools if provided
        if resolved_tools:
            payload["tools"] = self._convert_tools_to_gemini(resolved_tools)

        # Add tool_config if tool_choice is specified
        if resolved_tool_choice is not None:
            tool_config = self._convert_tool_choice_to_gemini(resolved_tool_choice)
            if tool_config:
                payload["tool_config"] = tool_config

        model_name = self.get_model_name()
        if should_stream:
            endpoint = "streamGenerateContent"
            url = f"{self.base_url}/models/{model_name}:{endpoint}?alt=sse&key={self.api_key}"
        else:
            endpoint = "generateContent"
            url = f"{self.base_url}/models/{model_name}:{endpoint}?key={self.api_key}"

        # Make HTTP request
        response = self.client.post(
            url,
            headers=self._get_headers(),
            json=payload
        )
        self._handle_error(response)

        if should_stream:
            def generate():
                seen_tools = False
                for chunk_data in self._parse_sse_stream(response):
                    chunk = self._normalize_chunk(chunk_data, seen_tools=seen_tools)
                    if chunk:
                        seen_tools = seen_tools or bool(chunk.choices[0].delta.tool_calls)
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
                Note: Google/Gemini doesn't have a direct parallel_tool_calls parameter,
                this is included for interface consistency but may not affect behavior.
            validate_tool_calls: If True, validate tool call arguments against the
                tool's JSON schema. Raises ToolCallValidationError on validation
                failure. Requires jsonschema package.
            max_tokens: Per-call override for max_tokens. If None, uses instance value.
            temperature: Per-call override for temperature. If None, uses instance value.
            top_p: Per-call override for top_p. If None, uses instance value.

        Returns:
            Either a ChatCompletion or an AsyncGenerator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)
        messages = self._normalize_tool_calls(messages)

        should_stream = stream if stream is not None else self.streaming
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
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
        # Note: parallel_tool_calls is resolved but Google doesn't support it directly
        _ = self._resolve_parallel_tool_calls(parallel_tool_calls)

        formatted_messages, system_instruction = self._format_messages(messages)

        # Prepare request payload
        payload: Dict[str, Any] = {
            "contents": formatted_messages,
            "generationConfig": self._create_generation_config(
                resolved_structured=resolved_structured,
                max_tokens=effective_max_tokens,
                temperature=effective_temperature,
                top_p=effective_top_p,
            ),
        }

        if system_instruction:
            payload["system_instruction"] = system_instruction

        # Add tools if provided
        if resolved_tools:
            payload["tools"] = self._convert_tools_to_gemini(resolved_tools)

        # Add tool_config if tool_choice is specified
        if resolved_tool_choice is not None:
            tool_config = self._convert_tool_choice_to_gemini(resolved_tool_choice)
            if tool_config:
                payload["tool_config"] = tool_config

        model_name = self.get_model_name()
        if should_stream:
            endpoint = "streamGenerateContent"
            url = f"{self.base_url}/models/{model_name}:{endpoint}?alt=sse&key={self.api_key}"
        else:
            endpoint = "generateContent"
            url = f"{self.base_url}/models/{model_name}:{endpoint}?key={self.api_key}"

        # Make async HTTP request
        response = await self.async_client.post(
            url,
            headers=self._get_headers(),
            json=payload
        )
        self._handle_error(response)

        if should_stream:
            async def generate():
                seen_tools = False
                async for chunk_data in self._parse_sse_stream_async(response):
                    chunk = self._normalize_chunk(chunk_data, seen_tools=seen_tools)
                    if chunk:
                        seen_tools = seen_tools or bool(chunk.choices[0].delta.tool_calls)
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
