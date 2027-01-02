"""Base language model interface."""

import functools
import warnings
from abc import ABC, abstractmethod
from contextlib import aclosing, closing
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    ClassVar,
    Dict,
    Generator,
    List,
    Optional,
    Union,
    cast,
)

import httpx

from esperanto.common_types import ChatCompletion, ChatCompletionChunk, Model, Tool
from esperanto.providers.llm.streaming import (
    STREAM_DONE,
    aiter_sse_events,
    iter_sse_events,
)
from esperanto.utils.connect import (
    HttpConnectionMixin,
    _DefaultConfig,
    _warn_private_config,
    read_stream_error,
)


class _DefaultMaxTokens(int):
    """Sentinel int marking an omitted max_tokens default."""


_DEFAULT_MAX_TOKENS: int = _DefaultMaxTokens(850)


def _request_tool_call(tc: Any, keep_metadata: bool) -> Dict[str, Any]:
    metadata = tc.get("metadata") if isinstance(tc, dict) else getattr(tc, "metadata", None)
    extra = {"metadata": metadata} if keep_metadata and metadata is not None else {}
    if isinstance(tc, dict):
        call = {key: value for key, value in tc.items() if key not in ("index", "metadata")}
        return {**call, **extra}
    try:
        return {
            "id": getattr(tc, "id", ""),
            "type": getattr(tc, "type", "function"),
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
            **extra,
        }
    except AttributeError as exc:
        raise TypeError("Expected a tool call with function.name and function.arguments") from exc


class _StreamEnd:
    """Tracks whether a stream reached its end.

    Every ``normalize`` sets ``finish_reason`` only on the chunk that ends a
    choice: OpenAI's ``finish_reason``, Anthropic's ``message_delta``, Cohere's
    ``message-end``, Gemini's ``finishReason`` and Ollama's ``done``. A request
    can ask for several choices (``n`` in ``extra_body``), so each one that
    appeared has to end. ``[DONE]`` ends them all.
    """

    def __init__(self) -> None:
        self.done = False  # the server sent [DONE]
        self._ended: Dict[int, bool] = {}  # by choice index

    def see(self, chunk: ChatCompletionChunk) -> None:
        for choice in chunk.choices:
            ended = self._ended.get(choice.index, False)
            self._ended[choice.index] = ended or bool(choice.finish_reason)

    @property
    def reached(self) -> bool:
        return self.done or (bool(self._ended) and all(self._ended.values()))


@dataclass
class LanguageModel(HttpConnectionMixin, ABC):
    """Base class for all language models."""

    api_key: Optional[str] = field(default=None, repr=False)
    base_url: Optional[str] = None
    model_name: Optional[str] = None
    max_tokens: int = _DEFAULT_MAX_TOKENS
    temperature: float = 1.0
    streaming: bool = False
    top_p: float = 0.9
    structured: Optional[Dict[str, Any]] = None
    organization: Optional[str] = None
    config: Optional[Dict[str, Any]] = field(default=None, repr=False)
    # Tool-related fields
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None
    _config: Dict[str, Any] = field(default_factory=_DefaultConfig, repr=False)

    @property
    def models(self) -> List[Model]:
        """List all available models for this provider.

        .. deprecated:: 2.8.0
            The `.models` property is deprecated and will be removed in 3.0.
            Use `AIFactory.get_provider_models(provider_name)` instead for static
            model discovery without creating provider instances.

        Returns:
            List[Model]: List of available models
        """
        warnings.warn(
            f"The `.models` property is deprecated and will be removed in 3.0. "
            f"Use AIFactory.get_provider_models('{self.provider}') instead for static "
            f"model discovery without creating provider instances.",
            DeprecationWarning,
            stacklevel=2
        )
        return self._get_models()

    @abstractmethod
    def _get_models(self) -> List[Model]:
        """Internal method to get available models.

        This method should be implemented by providers. The public `.models` property
        will emit a deprecation warning and call this method.

        Returns:
            List[Model]: List of available models
        """
        pass

    def __post_init__(self):
        """Initialize configuration after dataclass initialization."""
        _warn_private_config(self)
        # Initialize config with default values
        self._config = {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "streaming": self.streaming,
            "structured": self.structured,
            # Tool-related config
            "tools": self.tools,
            "tool_choice": self.tool_choice,
            "parallel_tool_calls": self.parallel_tool_calls,
        }

        # Update with any provided config
        if hasattr(self, "config") and self.config:
            self._config.update(self.config)
            self._apply_config_attributes(self._config)

    def _clean_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Remove None values from config dictionary."""
        return {k: v for k, v in config.items() if v is not None}

    def _resolve_tools(
        self, tools: Optional[List[Tool]] = None
    ) -> Optional[List[Tool]]:
        """Resolve tools from parameter or instance config.

        Call-time tools take precedence over instance-level tools.

        Args:
            tools: Tools passed at call time, or None to use instance tools.

        Returns:
            The resolved list of tools, or None if no tools configured.
        """
        if tools is not None:
            return tools
        return self.tools

    def _resolve_tool_choice(
        self, tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    ) -> Optional[Union[str, Dict[str, Any]]]:
        """Resolve tool_choice from parameter or instance config.

        Call-time tool_choice takes precedence over instance-level tool_choice.

        Args:
            tool_choice: Tool choice passed at call time, or None to use instance setting.

        Returns:
            The resolved tool_choice, or None if not configured.
        """
        if tool_choice is not None:
            return tool_choice
        return self.tool_choice

    def _resolve_parallel_tool_calls(
        self, parallel_tool_calls: Optional[bool] = None
    ) -> Optional[bool]:
        """Resolve parallel_tool_calls from parameter or instance config.

        Call-time parallel_tool_calls takes precedence over instance-level setting.

        Args:
            parallel_tool_calls: Parallel tool calls setting passed at call time,
                or None to use instance setting.

        Returns:
            The resolved parallel_tool_calls setting, or None for provider default.
        """
        if parallel_tool_calls is not None:
            return parallel_tool_calls
        return self.parallel_tool_calls

    def _is_max_tokens_explicit(self, max_tokens: Optional[int] = None) -> bool:
        """Return True when max_tokens was explicitly supplied by the caller."""
        return max_tokens is not None or not isinstance(
            self.max_tokens, _DefaultMaxTokens
        )

    def _resolve_max_tokens(self, max_tokens: Optional[int] = None) -> int:
        """Resolve max_tokens from parameter or instance config.

        Call-time max_tokens takes precedence over instance-level setting.

        Args:
            max_tokens: max_tokens passed at call time, or None to use instance value.

        Returns:
            The resolved max_tokens value.
        """
        if max_tokens is not None:
            return max_tokens
        return self.max_tokens

    def _resolve_temperature(self, temperature: Optional[float] = None) -> float:
        """Resolve temperature from parameter or instance config.

        Call-time temperature takes precedence over instance-level setting.

        Args:
            temperature: temperature passed at call time, or None to use instance value.

        Returns:
            The resolved temperature value.
        """
        if temperature is not None:
            return temperature
        return self.temperature

    def _resolve_top_p(self, top_p: Optional[float] = None) -> float:
        """Resolve top_p from parameter or instance config.

        Call-time top_p takes precedence over instance-level setting.

        Args:
            top_p: top_p passed at call time, or None to use instance value.

        Returns:
            The resolved top_p value.
        """
        if top_p is not None:
            return top_p
        return self.top_p

    # True when the provider reads ``ToolCall.metadata`` from the history. The
    # others never see it: their APIs may reject the unknown field.
    _READS_TOOL_CALL_METADATA: ClassVar[bool] = False

    def _normalize_tool_calls(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Replay response objects as request dicts without changing caller history."""
        normalized = []
        for message in messages:
            item = message.copy()
            if item.get("role") == "assistant" and item.get("tool_calls"):
                # SDK calls also expose attributes. Only replay request fields,
                # never the index used to assemble streaming deltas.
                item["tool_calls"] = [
                    _request_tool_call(tc, self._READS_TOOL_CALL_METADATA)
                    for tc in item["tool_calls"]
                ]
            normalized.append(item)
        return normalized

    def _warn_if_validate_with_streaming(
        self,
        validate_tool_calls: bool,
        stream: Optional[bool],
    ) -> None:
        """Emit a warning if validate_tool_calls is used with streaming.

        Tool call validation requires the complete response to validate arguments
        against the tool schema. With streaming, we receive partial chunks and
        cannot validate until all chunks are collected. This method warns users
        that their validate_tool_calls flag will be ignored.

        Args:
            validate_tool_calls: Whether validation was requested.
            stream: The stream parameter passed to chat_complete.
        """
        should_stream = stream if stream is not None else self.streaming
        if validate_tool_calls and should_stream:
            warnings.warn(
                "validate_tool_calls=True is ignored when streaming is enabled. "
                "Tool call validation requires the complete response.",
                UserWarning,
                stacklevel=3,
            )

    def _warn_dropped_sampling_params(
        self,
        model_name: str,
        temperature: Optional[float],
        top_p: Optional[float],
        *,
        stacklevel: int = 3,
    ) -> None:
        """Warn that sampling values are not sent to a reasoning model (D-003).

        Takes the resolved values. Esperanto's own defaults are dropped on every
        call that sets nothing, so a value equal to its default is not reported,
        even when it is passed explicitly. Call this directly from the public
        method, once per call, so the warning points at the caller.
        """
        dropped = []
        if temperature is not None and temperature != LanguageModel.temperature:
            dropped.append(f"temperature={temperature}")
        if top_p is not None and top_p != LanguageModel.top_p:
            dropped.append(f"top_p={top_p}")
        if dropped:
            warnings.warn(
                f"Model '{model_name}' is handled as a reasoning model, which takes "
                f"no temperature or top_p; dropping {' and '.join(dropped)} and "
                "using the model's default sampling.",
                UserWarning,
                stacklevel=stacklevel,
            )

    def _langchain_streaming(self) -> Optional[bool]:
        """Return the ``streaming`` value for ``to_langchain()``: True or None.

        LangChain reads an explicit ``streaming=False`` as "never stream", and
        ``.stream()`` then returns the whole answer in one chunk. In Esperanto,
        False only means that a call does not stream unless asked to, which is
        what LangChain does when the field is not set. Drop the None before
        building the model.
        """
        return True if self.streaming else None

    def _warn_if_langchain_dropped_temperature(
        self, model_name: str, chat_model: Any, temperature: Optional[float]
    ) -> None:
        """Warn when the LangChain model discarded the temperature it was given.

        ChatOpenAI removes it by itself for some model names, such as gpt-5. The
        rule has exceptions and belongs to LangChain, so compare the result
        instead of copying it. Call this directly from ``to_langchain()``, so the
        warning points at the caller.
        """
        if temperature is None or temperature == LanguageModel.temperature:
            return
        if getattr(chat_model, "temperature", temperature) is None:
            warnings.warn(
                f"LangChain sends no temperature to the reasoning model "
                f"'{model_name}'; dropping temperature={temperature} and using the "
                "model's default sampling.",
                UserWarning,
                stacklevel=4,
            )

    @abstractmethod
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
        pass

    @abstractmethod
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
        pass

    def clean_config(self) -> Dict[str, Any]:
        """Clean the configuration dictionary.

        Deprecated: will be removed in 3.0.

        Returns:
            Dict[str, Any]: The cleaned configuration.
        """
        warnings.warn(
            "clean_config() is deprecated and will be removed in 3.0. "
            "Read the model's attributes directly instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        config = {}
        for key, value in self.__dict__.items():
            if not key.startswith("_") and value is not None:
                config[key] = value
        return config

    def get_completion_kwargs(
        self, override_kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Get kwargs for completion API calls."""
        kwargs = {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "streaming": self.streaming,
        }

        if override_kwargs:
            kwargs.update(override_kwargs)

        return kwargs

    def get_model_name(self) -> str:
        """Get the model name.

        Returns:
            str: The model name.
        """
        # First try to get from config
        model_name = self._config.get("model_name")
        if model_name:
            return model_name

        # If not in config, use default
        return self._get_default_model()

    @property
    @abstractmethod
    def provider(self) -> str:
        """Get the provider name."""
        pass

    @abstractmethod
    def _get_default_model(self) -> str:
        """Get the default model name.

        Returns:
            str: The default model name.
        """
        pass

    def _raise_stream_error(self, response: httpx.Response) -> None:
        """Raise for a non-2xx streaming response whose body has been read.

        ``_handle_error`` gives 4xx/5xx the same message as a non-streaming
        call. A status it lets through (such as an unfollowed 3xx redirect)
        still raises, instead of looking like an empty completion.
        """
        self._handle_error(response)
        raise self._api_error(f"HTTP {response.status_code}")

    def _raise_stream_event_error(self, event: Dict[str, Any]) -> None:
        """Raise when an event reports a failure after the stream started.

        Without this, a cut answer looks like a complete one (D-002).
        """
        reason = read_stream_error(event)
        if reason is not None:
            raise self._api_error(reason)

    def _raise_unfinished_stream(self, empty: bool, finished: bool) -> None:
        """Raise when the stream closed before its final event.

        A clean close does not mean the answer is complete: without this, a
        cut answer looks like a complete one (D-002, issue #529). The stream
        is complete once every choice has a ``finish_reason`` or an SSE stream
        sends ``[DONE]``; either is enough, because servers and gateways do
        not all send both.
        """
        if empty:  # such as a 200 with a plain JSON body; not an empty answer
            raise self._api_error("the stream ended without any event")
        if not finished:
            raise self._api_error("the stream ended before its final event")

    def _stream_post(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        json: Dict[str, Any],
        normalize: Callable[[Dict[str, Any]], Optional[ChatCompletionChunk]],
        parse: Callable[[httpx.Response], Generator[Dict[str, Any], None, None]] = iter_sse_events,
    ) -> Generator[ChatCompletionChunk, None, None]:
        """POST a streaming request and yield chunks as the server sends them.

        The request is sent and its status checked before this returns, so
        HTTP errors raise from the call, where callers catch them (D-023).
        Only the body is read lazily. A non-2xx status raises
        ``RuntimeError``; 4xx/5xx go through ``_handle_error``, so the message
        matches a non-streaming call. An event that reports an error raises on
        iteration, after the chunks that came before it. So does a stream
        that ends without any event or before its final one.

        The response is closed when the stream ends, raises, or the caller
        closes the generator, even if it was never iterated.
        ``normalize`` maps one wire event to a chunk, or ``None`` to skip it.
        """
        chunks = self._stream_chunks(
            url, headers=headers, json=json, normalize=normalize, parse=parse
        )
        next(chunks)  # run up to the priming yield: send the request, check the status
        return cast(Generator[ChatCompletionChunk, None, None], chunks)

    def _stream_chunks(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        json: Dict[str, Any],
        normalize: Callable[[Dict[str, Any]], Optional[ChatCompletionChunk]],
        parse: Callable[[httpx.Response], Generator[Dict[str, Any], None, None]],
    ) -> Generator[Optional[ChatCompletionChunk], None, None]:
        """Yield ``None`` once the request succeeded, then the chunks."""
        with self.client.stream("POST", url, headers=headers, json=json) as response:
            if not response.is_success:
                response.read()
                self._raise_stream_error(response)
            yield None  # consumed by _stream_post
            empty = True
            end = _StreamEnd()
            with closing(parse(response)) as events:
                for event in events:
                    if event is STREAM_DONE:
                        end.done = True
                        continue
                    empty = False
                    self._raise_stream_event_error(event)
                    chunk = normalize(event)
                    if chunk is not None:
                        end.see(chunk)
                        yield chunk
            self._raise_unfinished_stream(empty, end.reached)

    async def _astream_post(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        json: Dict[str, Any],
        normalize: Callable[[Dict[str, Any]], Optional[ChatCompletionChunk]],
        parse: Callable[[httpx.Response], AsyncGenerator[Dict[str, Any], None]] = aiter_sse_events,
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Async twin of :meth:`_stream_post`."""
        chunks = self._astream_chunks(
            url, headers=headers, json=json, normalize=normalize, parse=parse
        )
        await chunks.__anext__()
        return cast(AsyncGenerator[ChatCompletionChunk, None], chunks)

    async def _astream_chunks(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        json: Dict[str, Any],
        normalize: Callable[[Dict[str, Any]], Optional[ChatCompletionChunk]],
        parse: Callable[[httpx.Response], AsyncGenerator[Dict[str, Any], None]],
    ) -> AsyncGenerator[Optional[ChatCompletionChunk], None]:
        """Async twin of :meth:`_stream_chunks`."""
        async with self.async_client.stream("POST", url, headers=headers, json=json) as response:
            if not response.is_success:
                await response.aread()
                self._raise_stream_error(response)
            yield None  # consumed by _astream_post
            empty = True
            end = _StreamEnd()
            async with aclosing(parse(response)) as events:
                async for event in events:
                    if event is STREAM_DONE:
                        end.done = True
                        continue
                    empty = False
                    self._raise_stream_event_error(event)
                    chunk = normalize(event)
                    if chunk is not None:
                        end.see(chunk)
                        yield chunk
            self._raise_unfinished_stream(empty, end.reached)

    def _get_provider_type(self) -> str:
        """Return provider type for timeout configuration.

        Returns:
            str: "language" for LLM providers
        """
        return "language"

    def _wrap_langchain_structured(self, chat_model: Any) -> Any:
        from esperanto.providers.llm.structured_output import (
            resolve_structured_output,
            wrap_langchain_structured_output,
        )

        if resolve_structured_output(self.structured):
            return wrap_langchain_structured_output(
                chat_model, self.get_model_name()
            )
        return chat_model

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        fn = cls.__dict__.get("to_langchain")
        if (
            fn is None
            or getattr(fn, "__isabstractmethod__", False)
            or getattr(fn, "_esperanto_structured_wrapped", False)
        ):
            return

        @functools.wraps(fn)
        def _wrapped_to_langchain(self: "LanguageModel", *args: Any, **kw: Any) -> Any:
            return self._wrap_langchain_structured(fn(self, *args, **kw))

        _wrapped_to_langchain._esperanto_structured_wrapped = True  # type: ignore[attr-defined]
        setattr(cls, "to_langchain", _wrapped_to_langchain)

    @abstractmethod
    def to_langchain(self) -> Any:
        """Convert to a LangChain chat model.

        Returns:
            BaseChatModel: A LangChain chat model instance specific to the provider.

        Raises:
            ImportError: If langchain_core is not installed.
        """
        pass
