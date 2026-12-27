"""Google Vertex AI language model provider."""

import os
from dataclasses import dataclass
from typing import (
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
from esperanto.providers.vertex_auth import VertexAuthMixin


@dataclass
class VertexLanguageModel(VertexAuthMixin, GeminiFormatMixin):
    """Google Vertex AI language model implementation."""

    vertex_project: Optional[str] = None
    vertex_location: Optional[str] = None
    credentials_file: Optional[str] = None

    # Preserve the original private converter names during migration.
    _convert_tools_to_vertex = GeminiFormatMixin._convert_tools_to_gemini
    _convert_tool_choice_to_vertex = GeminiFormatMixin._convert_tool_choice_to_gemini

    def __post_init__(self):
        """Initialize HTTP clients and authentication."""
        super().__post_init__()

        # Get project and location
        self.project_id = self.vertex_project or os.getenv("VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.location = self.vertex_location or os.getenv("VERTEX_LOCATION", "us-central1")

        if not self.project_id:
            raise ValueError(
                "Google Cloud project ID not found. Please set VERTEX_PROJECT or GOOGLE_CLOUD_PROJECT environment variable."
            )

        # Set base URL for Vertex AI
        self.base_url = (
            self.base_url or f"https://{self.location}-aiplatform.googleapis.com/v1"
        ).rstrip("/")

        # Load credentials (service account file, ADC, or None for gcloud fallback)
        self._load_credentials()

        # Initialize HTTP clients with configurable timeout
        self._create_http_clients()

        # Cache for access token (used when no google-auth credentials)
        self._access_token = None
        self._token_expiry = 0

        # Cache for LangChain model
        self._langchain_model = None

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for Vertex AI API requests."""
        return {
            "Authorization": f"Bearer {self._get_access_token()}",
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
            raise RuntimeError(f"Vertex AI API error: {error_message}")

    def _get_model_path(self) -> str:
        """Get the full model path for Vertex AI."""
        model_name = self.get_model_name()
        return f"projects/{self.project_id}/locations/{self.location}/publishers/google/models/{model_name}"

    def _get_models(self) -> List[Model]:
        """List all available models for this provider."""
        return [
            Model(
                id="gemini-2.5-flash",
                owned_by="Google",
                context_window=1000000,
            ),
            Model(
                id="gemini-2.5-pro",
                owned_by="Google",
                context_window=1000000,
            ),
        ]

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return "vertex"

    def _get_default_model(self) -> str:
        """Get the default model name."""
        return "gemini-2.5-flash"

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
                Note: Vertex AI doesn't have a direct parallel_tool_calls parameter,
                this is included for interface consistency but may not affect behavior.
            validate_tool_calls: If True, validate tool call arguments against the
                tool's JSON schema. Raises ToolCallValidationError on validation
                failure. Requires jsonschema package.

        Returns:
            Either a ChatCompletion or a Generator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)
        messages = self._normalize_tool_calls(messages)

        effective_max_tokens = self._resolve_max_tokens(max_tokens)
        effective_temperature = self._resolve_temperature(temperature)
        effective_top_p = self._resolve_top_p(top_p)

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

        # Resolve tool configuration
        resolved_tools = self._resolve_tools(tools)
        resolved_tool_choice = self._resolve_tool_choice(tool_choice)
        # Note: parallel_tool_calls is resolved but Vertex AI doesn't support it directly
        _ = self._resolve_parallel_tool_calls(parallel_tool_calls)

        formatted_messages, system_instruction = self._format_messages(messages)

        # Prepare request payload
        payload: Dict[str, Any] = {
            "contents": formatted_messages,
        }

        # Add generation config if provided
        generation_config = self._create_generation_config(
            resolved_structured=resolved_structured,
            max_tokens=effective_max_tokens,
            temperature=effective_temperature,
            top_p=effective_top_p,
        )
        if generation_config:
            payload["generationConfig"] = generation_config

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

        model_path = self._get_model_path()

        # Use regular endpoint for both streaming and non-streaming
        # Vertex AI REST API streaming may not be supported the same way
        url = f"{self.base_url}/{model_path}:generateContent"

        # Make HTTP request
        response = self.client.post(
            url,
            headers=self._get_headers(),
            json=payload
        )
        self._handle_error(response)

        if should_stream:
            # Vertex AI REST API doesn't support true streaming like other providers
            # So we'll simulate streaming by returning the complete response as a single chunk
            def generate():
                response_data = response.json()
                chunk = self._normalize_chunk(response_data)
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
                Note: Vertex AI doesn't have a direct parallel_tool_calls parameter,
                this is included for interface consistency but may not affect behavior.
            validate_tool_calls: If True, validate tool call arguments against the
                tool's JSON schema. Raises ToolCallValidationError on validation
                failure. Requires jsonschema package.

        Returns:
            Either a ChatCompletion or an AsyncGenerator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)
        messages = self._normalize_tool_calls(messages)

        effective_max_tokens = self._resolve_max_tokens(max_tokens)
        effective_temperature = self._resolve_temperature(temperature)
        effective_top_p = self._resolve_top_p(top_p)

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

        # Resolve tool configuration
        resolved_tools = self._resolve_tools(tools)
        resolved_tool_choice = self._resolve_tool_choice(tool_choice)
        # Note: parallel_tool_calls is resolved but Vertex AI doesn't support it directly
        _ = self._resolve_parallel_tool_calls(parallel_tool_calls)

        formatted_messages, system_instruction = self._format_messages(messages)

        # Prepare request payload
        payload: Dict[str, Any] = {
            "contents": formatted_messages,
        }

        # Add generation config if provided
        generation_config = self._create_generation_config(
            resolved_structured=resolved_structured,
            max_tokens=effective_max_tokens,
            temperature=effective_temperature,
            top_p=effective_top_p,
        )
        if generation_config:
            payload["generationConfig"] = generation_config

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

        model_path = self._get_model_path()

        # Use regular endpoint for both streaming and non-streaming
        # Vertex AI REST API streaming may not be supported the same way
        url = f"{self.base_url}/{model_path}:generateContent"

        # Make async HTTP request
        response = await self.async_client.post(
            url,
            headers=await self._aget_headers(),
            json=payload
        )
        self._handle_error(response)

        if should_stream:
            # Vertex AI REST API doesn't support true streaming like other providers
            # So we'll simulate streaming by returning the complete response as a single chunk
            async def generate():
                response_data = response.json()
                chunk = self._normalize_chunk(response_data)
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

    def to_langchain(self):
        """Convert to a LangChain chat model."""
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as e:
            raise ImportError(
                "Langchain integration requires langchain_google_genai. "
                "Install with: uv add langchain_google_genai or pip install langchain_google_genai"
            ) from e

        if not self._langchain_model:
            model_name = self.get_model_name()
            if not model_name:
                raise ValueError("Model name must be set to use Langchain integration.")

            kwargs = dict(
                model=model_name,
                project=self.project_id,
                location=self.location,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=self.top_p,
                timeout=self._get_timeout(),
            )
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
            if self._credentials is not None:
                kwargs["credentials"] = self._credentials

            default_base_url = f"https://{self.location}-aiplatform.googleapis.com/v1"
            if self.base_url and self.base_url != default_base_url:
                # The SDK inserts api_version (v1beta1 by default) between the
                # base URL and projects/...; an empty version makes it request
                # {base_url}/projects/..., the same URL chat_complete() uses.
                kwargs["base_url"] = self.base_url
                kwargs["api_version"] = ""

            self._langchain_model = ChatGoogleGenerativeAI(**kwargs)
        return self._langchain_model
