"""Azure OpenAI language model provider."""

import json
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
from pydantic import SecretStr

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

if TYPE_CHECKING:
    from langchain_openai import AzureChatOpenAI, ChatOpenAI


class AzureLanguageModel(LanguageModel):
    """Azure OpenAI language model implementation using direct HTTP."""

    def __post_init__(self):
        """Initialize with Azure-specific configuration."""
        # Call parent's post_init to handle config initialization
        super().__post_init__()

        # Resolve configuration with priority: config dict → modality env var → generic env var
        self.api_key = (
            self.api_key or
            self._config.get("api_key") or
            os.getenv("AZURE_OPENAI_API_KEY_LLM") or
            os.getenv("AZURE_OPENAI_API_KEY")
        )

        self.azure_endpoint = (
            self.base_url or
            self._config.get("azure_endpoint") or
            os.getenv("AZURE_OPENAI_ENDPOINT_LLM") or
            os.getenv("AZURE_OPENAI_ENDPOINT")
        )
        if self.azure_endpoint:
            self.azure_endpoint = self.azure_endpoint.rstrip("/")

        self.api_version = (
            self._config.get("api_version") or
            os.getenv("AZURE_OPENAI_API_VERSION_LLM") or
            os.getenv("OPENAI_API_VERSION") or  # Backward compatibility
            os.getenv("AZURE_OPENAI_API_VERSION")
        )

        # deployment_name is model_name for Azure
        self.deployment_name = self.model_name or self._get_default_model()

        # Validate required parameters
        if not self.api_key:
            raise ValueError(
                "Azure OpenAI API key not found. Set AZURE_OPENAI_API_KEY_LLM "
                "or AZURE_OPENAI_API_KEY environment variable, or provide in config."
            )
        if not self.azure_endpoint:
            raise ValueError(
                "Azure OpenAI endpoint not found. Set AZURE_OPENAI_ENDPOINT_LLM "
                "or AZURE_OPENAI_ENDPOINT environment variable, or provide in config."
            )
        if not self.api_version and not self._is_v1_endpoint:
            raise ValueError(
                "Azure OpenAI API version not found. Set AZURE_OPENAI_API_VERSION_LLM "
                "or AZURE_OPENAI_API_VERSION environment variable, or provide in config. "
                "Alternatively, point the endpoint at the v1 API (ending in "
                "'/openai/v1'), which does not require an API version."
            )
        if not self.deployment_name:
            raise ValueError("Azure OpenAI deployment name (model_name) not found")

        # Initialize httpx clients with configurable timeout
        self._create_http_clients()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for Azure API requests."""
        return {
            "api-key": self.api_key or "",  # Azure uses api-key, not Bearer
            "Content-Type": "application/json",
        }

    @property
    def _is_v1_endpoint(self) -> bool:
        """Whether the endpoint targets Azure's v1 GA API (``.../openai/v1``)."""
        return (self.azure_endpoint or "").rstrip("/").endswith("/openai/v1")

    def _build_url(self, path: str) -> str:
        """Build the Azure OpenAI request URL.

        Classic: {endpoint}/openai/deployments/{deployment}/{path}?api-version={version}
        v1 (endpoint ends in /openai/v1): {endpoint}/{path}, with the deployment
        sent as ``model`` in the request and ``api-version`` only when configured.
        """
        endpoint = self.azure_endpoint.rstrip('/')
        if self._is_v1_endpoint:
            url = f"{endpoint}/{path}"
            if self.api_version:
                url += f"?api-version={self.api_version}"
            return url
        return f"{endpoint}/openai/deployments/{self.deployment_name}/{path}?api-version={self.api_version}"

    def _handle_error(self, response: httpx.Response) -> None:
        """Handle HTTP error responses."""
        if response.status_code >= 400:
            try:
                error_data = response.json()
                error_message = error_data.get("error", {}).get("message", f"HTTP {response.status_code}")
            except Exception:
                error_message = f"HTTP {response.status_code}: {response.text}"
            raise RuntimeError(f"Azure OpenAI API error: {error_message}")

    def _get_models(self) -> List[Model]:
        """List available models for this provider.

        Note: Azure doesn't have a models API endpoint - it uses deployments.
        Returns an empty list since model discovery isn't available.
        """
        return []

    def _convert_tools_to_openai(
        self, tools: Optional[List[Tool]]
    ) -> Optional[List[Dict[str, Any]]]:
        """Convert Esperanto tools to OpenAI/Azure format.

        Args:
            tools: List of Esperanto Tool objects.

        Returns:
            List of tools in OpenAI/Azure API format, or None if no tools provided.
        """
        if not tools:
            return None
        result = []
        for tool in tools:
            tool_dict: Dict[str, Any] = {
                "type": tool.type,
                "function": {
                    "name": tool.function.name,
                    "description": tool.function.description,
                    "parameters": tool.function.parameters,
                },
            }
            # Add strict mode if specified
            if tool.function.strict is not None:
                tool_dict["function"]["strict"] = tool.function.strict
            result.append(tool_dict)
        return result

    def _normalize_response(self, response_data: Dict[str, Any]) -> ChatCompletion:
        """Normalize Azure response to our format."""
        choices = []
        for choice in response_data["choices"]:
            message_data = choice.get("message", {})

            # Extract tool_calls if present
            tool_calls = None
            if "tool_calls" in message_data and message_data["tool_calls"]:
                tool_calls = [
                    ToolCall(
                        id=tc["id"],
                        type=tc.get("type", "function"),
                        function=FunctionCall(
                            name=tc["function"]["name"],
                            arguments=tc["function"]["arguments"],
                        ),
                    )
                    for tc in message_data["tool_calls"]
                ]

            choices.append(
                Choice(
                    index=choice["index"],
                    message=Message(
                        content=message_data.get("content") or "",
                        role=message_data.get("role", "assistant"),
                        tool_calls=tool_calls,
                    ),
                    finish_reason=choice.get("finish_reason"),
                )
            )

        return ChatCompletion(
            id=response_data["id"],
            choices=choices,
            created=response_data["created"],
            model=response_data["model"],
            provider=self.provider,
            usage=Usage(
                completion_tokens=response_data.get("usage", {}).get("completion_tokens", 0),
                prompt_tokens=response_data.get("usage", {}).get("prompt_tokens", 0),
                total_tokens=response_data.get("usage", {}).get("total_tokens", 0),
            ),
        )

    def _normalize_chunk(self, chunk_data: Dict[str, Any]) -> ChatCompletionChunk:
        """Normalize Azure stream chunk to our format."""
        return ChatCompletionChunk(
            id=chunk_data["id"],
            choices=[
                StreamChoice(
                    index=choice["index"],
                    delta=DeltaMessage(
                        content=choice.get("delta", {}).get("content", ""),
                        role=choice.get("delta", {}).get("role", "assistant"),
                        function_call=choice.get("delta", {}).get("function_call"),
                        tool_calls=choice.get("delta", {}).get("tool_calls"),
                    ),
                    finish_reason=choice.get("finish_reason"),
                )
                for choice in chunk_data["choices"]
            ],
            created=chunk_data["created"],
            model=chunk_data.get("model", ""),
        )

    def _parse_sse_stream(self, response: httpx.Response) -> Generator[Dict[str, Any], None, None]:
        """Parse Server-Sent Events stream from Azure chat completions."""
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
        """Parse Server-Sent Events stream from Azure chat completions asynchronously."""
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

    def _is_gpt6_model(self) -> bool:
        """Match GPT-6 deployment aliases and versions without matching GPT-60."""
        name = self.deployment_name.lower()
        return name == "gpt-6" or name.startswith(("gpt-6-", "gpt-6."))

    def _is_reasoning_model(self) -> bool:
        """Infer reasoning support from the Azure deployment name."""
        return self._is_gpt6_model() or self.deployment_name.lower().startswith(
            ("o1", "o3", "o4", "gpt-5")
        )

    def _get_api_kwargs(
        self,
        override_kwargs: Optional[Dict[str, Any]] = None,
        resolved_structured: Optional[ResolvedStructuredOutput] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Get kwargs for Azure API calls, using current instance attributes and overrides."""
        is_reasoning_model = self._is_reasoning_model()

        # Track per-call explicit overrides so the magic-default skip below
        # does not silently drop them (issue #102 + cubic feedback).
        max_tokens_explicit = max_tokens is not None

        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        effective_temperature = temperature if temperature is not None else self.temperature
        effective_top_p = top_p if top_p is not None else self.top_p

        effective_kwargs = {
            "model": self.deployment_name,
        }

        # Handle token parameters
        if is_reasoning_model:
            # Skip max_tokens if it's the instance default (850) on reasoning models
            # AND was not explicitly supplied as a per-call override.
            if effective_max_tokens != 850 or max_tokens_explicit:
                effective_kwargs["max_completion_tokens"] = effective_max_tokens
        else:
            effective_kwargs["max_tokens"] = effective_max_tokens

        # Handle temperature and top_p - reasoning models don't support these
        if not is_reasoning_model:
            effective_kwargs["temperature"] = effective_temperature
            effective_kwargs["top_p"] = effective_top_p

        effective_kwargs["stream"] = self.streaming

        if resolved_structured is None:
            resolved_structured = resolve_structured_output(
                self.structured,
                allow_string_json_alias=True,
            )
        if resolved_structured:
            effective_kwargs["response_format"] = resolved_structured.response_format

        if override_kwargs:
            effective_kwargs.update(override_kwargs)

        return {k: v for k, v in effective_kwargs.items() if v is not None}

    def _chat_complete_streaming(
        self, messages: List[Dict[str, Any]], api_kwargs: Dict[str, Any]
    ) -> Generator[ChatCompletionChunk, None, None]:
        """Handle streaming chat completion."""
        url = self._build_url("chat/completions")
        with self.client.stream(
            "POST",
            url,
            headers=self._get_headers(),
            json={"messages": messages, "stream": True, **api_kwargs},
        ) as response:
            self._handle_error(response)
            for chunk_data in self._parse_sse_stream(response):
                # Azure can emit metadata-only chunks (e.g., content-filter
                # results) before the content stream begins. These chunks
                # carry an empty `choices` list. Skip them so the iterator
                # contract matches OpenAI (every yielded chunk has at least
                # one choice). Caught by Phase C of the integration→main
                # pre-flight review of #141 — provider parity gap.
                if not chunk_data.get("choices"):
                    continue
                yield self._normalize_chunk(chunk_data)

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

        Returns:
            Either a ChatCompletion or a Generator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)
        if self._is_reasoning_model():
            self._warn_dropped_sampling_params(
                self.deployment_name,
                self._resolve_temperature(temperature),
                self._resolve_top_p(top_p),
            )
        messages = self._normalize_tool_calls(messages)
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
        effective_stream_setting = stream if stream is not None else self.streaming
        if resolved_structured and resolved_structured.is_schema_mode and effective_stream_setting:
            raise ValueError(
                "structured type 'json_schema' is not supported with streaming. "
                "Set stream=False."
            )

        call_override_kwargs: Dict[str, Any] = {}
        if stream is not None:
            call_override_kwargs["stream"] = stream

        # Resolve per-call overrides
        # Per-call values flow raw into _get_api_kwargs which tracks
        # explicit-ness for the magic-default skip (issue #102 + cubic feedback).

        # Resolve tool configuration
        resolved_tools = self._resolve_tools(tools)
        resolved_tool_choice = self._resolve_tool_choice(tool_choice)
        resolved_parallel = self._resolve_parallel_tool_calls(parallel_tool_calls)

        api_kwargs = self._get_api_kwargs(
            override_kwargs=call_override_kwargs,
            resolved_structured=resolved_structured,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        effective_stream_setting = api_kwargs.pop("stream", False)

        # Add tool-related parameters if configured
        if resolved_tools:
            api_kwargs["tools"] = self._convert_tools_to_openai(resolved_tools)
        if resolved_tool_choice is not None:
            api_kwargs["tool_choice"] = resolved_tool_choice
        if resolved_parallel is not None:
            api_kwargs["parallel_tool_calls"] = resolved_parallel

        if effective_stream_setting:
            # Return streaming generator
            return self._chat_complete_streaming(messages, api_kwargs)
        else:
            # Non-streaming request
            url = self._build_url("chat/completions")
            response = self.client.post(
                url,
                headers=self._get_headers(),
                json={"messages": messages, "stream": False, **api_kwargs},
            )
            self._handle_error(response)
            result = self._normalize_response(response.json())

            # Validate tool calls if requested
            if validate_tool_calls and resolved_tools:
                for choice in result.choices:
                    if choice.message.tool_calls:
                        _validate_tool_calls(choice.message.tool_calls, resolved_tools)

            result = apply_structured_output(result, resolved_structured)

            return result

    async def _achat_complete_streaming(
        self, messages: List[Dict[str, Any]], api_kwargs: Dict[str, Any]
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Handle async streaming chat completion."""
        url = self._build_url("chat/completions")
        async with self.async_client.stream(
            "POST",
            url,
            headers=self._get_headers(),
            json={"messages": messages, "stream": True, **api_kwargs},
        ) as response:
            self._handle_error(response)
            async for chunk_data in self._parse_sse_stream_async(response):
                # See sync variant above — Azure metadata-only chunks have
                # empty `choices`; skip for provider parity.
                if not chunk_data.get("choices"):
                    continue
                yield self._normalize_chunk(chunk_data)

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

        Returns:
            Either a ChatCompletion or an AsyncGenerator yielding ChatCompletionChunks
            if streaming. When the model calls tools, the response message will
            have tool_calls populated.
        """
        # Warn if validate_tool_calls is used with streaming
        self._warn_if_validate_with_streaming(validate_tool_calls, stream)
        if self._is_reasoning_model():
            self._warn_dropped_sampling_params(
                self.deployment_name,
                self._resolve_temperature(temperature),
                self._resolve_top_p(top_p),
            )
        messages = self._normalize_tool_calls(messages)
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
        effective_stream_setting = stream if stream is not None else self.streaming
        if resolved_structured and resolved_structured.is_schema_mode and effective_stream_setting:
            raise ValueError(
                "structured type 'json_schema' is not supported with streaming. "
                "Set stream=False."
            )

        call_override_kwargs: Dict[str, Any] = {}
        if stream is not None:
            call_override_kwargs["stream"] = stream

        # Resolve per-call overrides
        # Per-call values flow raw into _get_api_kwargs which tracks
        # explicit-ness for the magic-default skip (issue #102 + cubic feedback).

        # Resolve tool configuration
        resolved_tools = self._resolve_tools(tools)
        resolved_tool_choice = self._resolve_tool_choice(tool_choice)
        resolved_parallel = self._resolve_parallel_tool_calls(parallel_tool_calls)

        api_kwargs = self._get_api_kwargs(
            override_kwargs=call_override_kwargs,
            resolved_structured=resolved_structured,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        effective_stream_setting = api_kwargs.pop("stream", False)

        # Add tool-related parameters if configured
        if resolved_tools:
            api_kwargs["tools"] = self._convert_tools_to_openai(resolved_tools)
        if resolved_tool_choice is not None:
            api_kwargs["tool_choice"] = resolved_tool_choice
        if resolved_parallel is not None:
            api_kwargs["parallel_tool_calls"] = resolved_parallel

        if effective_stream_setting:
            # Return async streaming generator
            return self._achat_complete_streaming(messages, api_kwargs)
        else:
            # Non-streaming async request
            url = self._build_url("chat/completions")
            response = await self.async_client.post(
                url,
                headers=self._get_headers(),
                json={"messages": messages, "stream": False, **api_kwargs},
            )
            self._handle_error(response)
            result = self._normalize_response(response.json())

            # Validate tool calls if requested
            if validate_tool_calls and resolved_tools:
                for choice in result.choices:
                    if choice.message.tool_calls:
                        _validate_tool_calls(choice.message.tool_calls, resolved_tools)

            result = apply_structured_output(result, resolved_structured)

            return result

    def to_langchain(
        self, **kwargs: Any
    ) -> Union["AzureChatOpenAI", "ChatOpenAI"]:
        """Convert to a LangChain chat model.

        Classic endpoints return an ``AzureChatOpenAI`` bound to the deployment.
        v1 endpoints (ending in ``/openai/v1``) return a ``ChatOpenAI`` pointed at
        the endpoint, with the deployment as ``model`` and ``api-version`` sent
        as a query parameter only when configured, matching the native path.

        Raises:
            ImportError: If langchain_openai is not installed.
        """
        try:
            from langchain_openai import AzureChatOpenAI, ChatOpenAI
        except ImportError as e:
            raise ImportError(
                "LangChain or langchain-openai not installed. "
                "Please install with `pip install langchain_openai`"
            ) from e

        model_kwargs: Dict[str, Any] = {}
        resolved_structured = resolve_structured_output(
            self.structured,
            allow_string_json_alias=True,
        )
        if resolved_structured:
            model_kwargs["response_format"] = resolved_structured.response_format

        is_gpt6 = self._is_gpt6_model()

        langchain_kwargs: Dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "streaming": self.streaming,
            "api_key": SecretStr(self.api_key) if self.api_key else None,
            "model_kwargs": model_kwargs,
        }
        if self._is_v1_endpoint:
            # v1 GA API: plain OpenAI client against {endpoint}, deployment as model.
            langchain_kwargs["base_url"] = self.azure_endpoint
            langchain_kwargs["model"] = self.deployment_name
            # ChatOpenAI has no api_version field: route a caller override to the
            # query string, as classic mode accepts it. Precedence: api_version
            # override, then a caller default_query, then the instance setting.
            query = dict(kwargs.pop("default_query", None) or {})
            if "api_version" in kwargs:
                override = kwargs.pop("api_version")
                if override:
                    query["api-version"] = override
                else:
                    query.pop("api-version", None)
            elif self.api_version:
                query.setdefault("api-version", self.api_version)
            if query:
                langchain_kwargs["default_query"] = query
        else:
            langchain_kwargs["azure_deployment"] = self.deployment_name
            langchain_kwargs["api_version"] = self.api_version
            langchain_kwargs["azure_endpoint"] = self.azure_endpoint

        # Reuse a separate pair so LangChain can outlive this provider.
        try:
            sync_client, async_client = self._create_langchain_http_clients()
            langchain_kwargs["http_client"] = sync_client
            langchain_kwargs["http_async_client"] = async_client
        except (TypeError, AttributeError):
            # httpx types might be mocked in tests, skip passing clients
            pass

        if self._is_reasoning_model():
            # Normalize the alias before merging overrides so the instance limit
            # cannot mask an explicit max_tokens (including 850).
            if "max_tokens" in kwargs:
                limit = kwargs.pop("max_tokens")
                kwargs.setdefault("max_completion_tokens", limit)
            elif "max_completion_tokens" not in kwargs and self.max_tokens != 850:
                langchain_kwargs["max_completion_tokens"] = self.max_tokens
            # GPT-6 drops a sampling override too. The other models hand it to
            # LangChain, so the instance value it replaces is not reported.
            overrides = kwargs if is_gpt6 else dict.fromkeys(kwargs)
            self._warn_dropped_sampling_params(
                self.deployment_name,
                overrides.get("temperature", self.temperature),
                overrides.get("top_p", self.top_p),
            )
            if not is_gpt6:
                langchain_kwargs["temperature"] = 1
                langchain_kwargs["top_p"] = None
        else:
            langchain_kwargs["max_tokens"] = self.max_tokens

        langchain_kwargs.update(kwargs)

        final_lc_kwargs = {k: v for k, v in langchain_kwargs.items() if v is not None or k == "api_key"}

        # Remove model_kwargs if it's empty and not explicitly passed
        if not final_lc_kwargs.get("model_kwargs") and "model_kwargs" not in kwargs:
            final_lc_kwargs.pop("model_kwargs", None)

        final_lc_kwargs = self._clean_config(final_lc_kwargs)
        if is_gpt6:
            # Keep explicit None after cleaning so LangChain cannot fill sampling defaults.
            final_lc_kwargs["temperature"] = None
            final_lc_kwargs["top_p"] = None

        chat_class = ChatOpenAI if self._is_v1_endpoint else AzureChatOpenAI
        chat_model = chat_class(**final_lc_kwargs)
        self._warn_if_langchain_dropped_temperature(
            self.deployment_name, chat_model, final_lc_kwargs.get("temperature")
        )
        return chat_model

    @property
    def provider(self) -> str:
        return "azure"

    def _get_default_model(self) -> str:
        """Get the default model name (deployment name for Azure).

        For Azure, model_name (deployment name) is required for actual usage.
        Returns empty string if no model is configured - the validation in __post_init__
        will catch this and raise an error.
        """
        return ""
