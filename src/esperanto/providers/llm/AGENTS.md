# Language Model Providers

Language model (LLM) provider implementations for chat completion APIs.

## Files

- **`base.py`**: Abstract base class `LanguageModel` defining the interface all providers must implement
- **`openai.py`**: OpenAI models (including reasoning models)
- **`anthropic.py`**: Anthropic Claude models (native Messages API)
- **`google.py`**: Google Gemini models
- **`gemini_format.py`**: Shared Google and Vertex message mapping, tool conversion, generation settings and normalization. Google and Vertex both stream from `:streamGenerateContent?alt=sse` through `_stream_normalizer()`. Keep auth and transport in each provider. Test shared changes in `test_gemini_format.py`.
- **`azure.py`**: Azure OpenAI Service integration
- **`ollama.py`**: Local Ollama models
- **`groq.py`**: Groq inference API
- **`mistral.py`**: Mistral AI models
- **`deepseek.py`**: DeepSeek models
- **`xai.py`**: xAI (X.AI) models
- **`perplexity.py`**: Perplexity AI models
- **`openrouter.py`**: OpenRouter unified API
- **`vertex.py`**: Google Vertex AI
- **`cohere.py`**: Cohere models (native v2 chat API, documents/citations passthrough)
- **`openai_compatible.py`**: Generic OpenAI-compatible API provider (for custom endpoints)
- **`profiles.py`**: `OpenAICompatibleProfile` — config-driven virtual providers built on the OpenAI-compatible provider
- **`structured_output.py`**: Shared structured-output machinery (see Structured Output below)
- **`streaming.py`**: Line-buffered SSE and NDJSON parsers shared by every provider (see Streaming Implementation below)

## Patterns

### Base Class Contract

All providers inherit from `LanguageModel` (`base.py`) and must:

1. **Implement abstract methods**:
   - `chat_complete()`: Synchronous chat completion
   - `achat_complete()`: Async chat completion
   - `_get_models()`: Return list of available models
   - `_get_default_model()`: Return default model name
   - `to_langchain()`: Convert to LangChain chat model
   - `provider` property: Return provider name string

2. **Override `__post_init__()`**:
   - Call `super().__post_init__()` first
   - Set `api_key` from parameter or environment variable
   - Set `base_url` (use default if not provided)
   - Call `self._create_http_clients()` last to initialize client state

3. **Error Handling**:
   - Implement `_handle_error()` to parse provider-specific error responses
   - Raise `RuntimeError` with descriptive messages

### Response Normalization

Providers convert API responses to Esperanto's common types:

- **Non-streaming**: Return `ChatCompletion` object
- **Streaming**: Yield `ChatCompletionChunk` objects
- Use helper methods like `_normalize_response()` and `_normalize_stream_chunk()`

### Configuration Management

- Providers use `self._config` dict (initialized in base class)
- Call `get_model_name()` to retrieve model from config or use default
- Use `get_completion_kwargs()` for common parameters (max_tokens, temperature, etc.)

### HTTP Client Pattern

All providers use httpx for HTTP requests:

```python
def __post_init__(self):
    super().__post_init__()
    self.api_key = self.api_key or os.getenv("PROVIDER_API_KEY")
    self.base_url = self.base_url or "https://api.provider.com/v1"
    self._create_http_clients()  # Initializes state; default clients are created on first use
```

`HttpConnectionMixin` (`utils/connect.py`) applies timeout and SSL configuration when it creates a default client. Injected clients retain their caller-provided settings.

### Streaming Implementation

`LanguageModel._stream_post()` / `_astream_post()` own the streaming request.
They send the request and check the status before returning, and stream only the
body lazily: the internal generator is primed up to a `yield None` placed after
the status check, inside the `client.stream()` block. Keep it that way. Callers
catch HTTP errors around the call, so a request sent on the first iteration
would break them ([D-023](../../../../decisions/D-023-deprecate-before-removing.md)).

On a non-2xx status the helpers read the body and raise `RuntimeError`: 4xx/5xx
through `_handle_error()`, so the message matches the non-streaming path, and any
other status, such as an unfollowed redirect, with a generic message. The
response is closed when the stream ends, raises, or the caller closes the
generator, even if it was never iterated. Never use `client.post()` for
`stream=True`: httpx reads the whole body before `post()` returns, so every
chunk would arrive at once.

A provider passes the URL, headers, payload and a `normalize` callable that maps
one wire event to a `ChatCompletionChunk`, or `None` to skip it. `parse`
defaults to `iter_sse_events` (OpenAI dialect, Anthropic, Cohere, Gemini);
Ollama passes `iter_ndjson_events`. The parsers in `streaming.py`
buffer partial lines, so an event split across network reads is parsed once
complete. They split lines only at CR, LF or CRLF. Do not use `iter_lines()`: it
also breaks on U+2028, U+2029 and U+0085, which are valid inside a JSON string,
and the event would be lost.

Providers whose chunks need per-stream state (tool calls seen so far, one id for
every chunk) expose `_stream_normalizer()`, which returns a fresh closure per
call. Every chunk of a stream carries the same `id`: Anthropic's
`message_start` id, Cohere's `message-start` id, Gemini's `responseId`, or one
generated id.

Streaming tests fake the HTTP transport with `tests/providers/llm/fake_stream.py`
(`serve()` plus wire-format builders) instead of mocking `post` or `iter_text`.
`test_streaming_transport.py` runs the conformance checks (first chunk before
the body ends, split events, HTTP errors from the call, early close) on every provider; add
new providers to its `CASES`.

### Structured Output

Providers support structured output via `self.structured` parameter. Both JSON
mode (`{"type": "json_object"}`) and schema mode
(`{"type": "json_schema", "schema": <Pydantic class or JSON Schema dict>}`) are
supported. Shared machinery lives in `structured_output.py`:

- `resolve_structured_output()` normalizes `self.structured` into a
  `ResolvedStructuredOutput` (canonical OpenAI-shaped `response_format`).
- `apply_structured_output(result, resolved)` centralizes the tool-calls guard
  (skip parsing when the model returned tool calls; the choice is kept unchanged), the empty-content check
  (any structured mode: empty/whitespace content raises `EmptyCompletionError`
  with the choice's `finish_reason`), and schema-mode per-choice parsing; it sets
  `message.structured` on each choice. Both checks skip leading `<think>...</think>`
  blocks without changing `message.content` or values inside the JSON.
- `parse_structured_output_content()` validates content (Pydantic `model_validate`
  or `jsonschema` for dict schemas), raising `StructuredOutputValidationError`.
- `is_json_schema_unsupported_error()` detects "endpoint can't do json_schema"
  errors so providers raise one clear message.

Per-provider request shape (schema mode):

- OpenAI / Azure / Groq / Mistral / Perplexity / OpenRouter / OpenAI-compatible:
  `response_format={"type": "json_schema", ...}`
- Google / Vertex: `generationConfig.responseJsonSchema`
- Anthropic: `output_config.format` (native, requires Opus 4.5+/Sonnet 4.5+/Haiku 4.5)
- Ollama: `format=<schema dict>`
- Cohere: `response_format={"type": "json_object", "schema": ...}`

Anthropic has no enforceable JSON mode: `{"type": "json"}` sends no constraint
(prompt-guided only) and emits a `UserWarning`; only `json_schema` is enforced.
Anthropic `stop_reason` maps to OpenAI `finish_reason` vocabulary
(`end_turn`→`stop`, `tool_use`→`tool_calls`, `max_tokens`→`length`,
`refusal`→`content_filter`).
Ollama (native path) derives `finish_reason` from `done_reason`: tool calls →
`tool_calls`, else `length` → `length`, else `stop`. When streaming, only the
final chunk (`done: true`) carries a `finish_reason`. Track tool calls across
the whole stream, including deltas before the final chunk.

The parsed object is exposed at `response.structured` (a property mirroring
`content`, reading `choices[0].message.structured`). Schema mode is non-streaming
in v1 (`stream=True` raises `ValueError`).

## Integration

- Imported by `factory.py` via `AIFactory._provider_modules["language"]`
- Registered with provider name (e.g., "openai", "anthropic")
- Uses types from `esperanto.common_types`
- Inherits `HttpConnectionMixin` from `esperanto.utils.connect` (which combines `TimeoutMixin` and `SSLMixin`)

## Gotchas

- **Always call `super().__post_init__()` first** - base class initializes `_config` dict
- **Call `_create_http_clients()` last** in `__post_init__` - requires api_key and base_url to be set
- **API key validation**: Check for None and raise ValueError with helpful message
- **Model filtering**: When implementing `_get_models()`, filter out non-language models (e.g., OpenAI filters to only `gpt` models, not embeddings/TTS/etc)
- **Streaming detection**: Use `stream = stream if stream is not None else self.streaming` to allow per-request override
- **LangChain conversion**: Must handle optional LangChain dependencies gracefully, raise ImportError if not installed
- **Default models**: `_get_default_model()` should return a widely available, stable model (not the latest/most expensive)
- **Base URL normalization**: Strip trailing slashes from base_url to avoid double-slash issues
- **Environment variable naming**: Follow pattern `{PROVIDER}_API_KEY` (all caps)
- **Deprecation warnings**: Use `_get_models()` internally (not `.models` property which is deprecated)
- **Azure API modes**: `azure.py` infers Azure's v1 GA API when `azure_endpoint` ends in `/openai/v1` (no config flag). v1 URL is `{endpoint}/chat/completions`, versionless unless `api_version` is set (then `?api-version=` is appended); `api_version` is only required in classic mode (`{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=...`). The deployment is always sent as `model` in the body. `to_langchain()` is not adapted for v1 endpoints. See `docs/providers/azure.md`

## When Adding a New Provider

1. Create new file `provider_name.py`
2. Import `LanguageModel` from `esperanto.providers.llm.base`
3. Define class inheriting from `LanguageModel`
4. Implement all abstract methods
5. Add `__post_init__()` following the pattern above
6. Create response normalization helpers
7. Add provider to `factory.py` in `_provider_modules["language"]` dict
8. Add optional import in `src/esperanto/__init__.py`
9. Write tests in `tests/providers/llm/test_provider_name.py`
10. Add documentation in `docs/providers/provider_name.md`

## Common Patterns Across Providers

### Message Format Transformation

Most providers expect different message formats:

- **OpenAI**: `{"role": "user", "content": "..."}`
- **Anthropic**: Requires system messages separate from message list
- **Google**: Uses `{"role": "user", "parts": [{"text": "..."}]}`

Implement `_convert_messages()` or similar to transform Esperanto's standard format.

### Tool/Function Calling

Use `_normalize_tool_calls` before serializing assistant history. Accept dictionaries, Esperanto ToolCall objects and SDK objects without mutating the original messages or replaying streaming indices.

Esperanto provides unified tool calling across all providers. The base class defines tool-related parameters:

- `tools: Optional[List[Tool]]` - List of tools the model can call
- `tool_choice: Optional[Union[str, Dict[str, Any]]]` - Controls tool usage ("auto", "required", "none", or specific tool)
- `parallel_tool_calls: Optional[bool]` - Allow multiple tool calls per response

Cohere named choices require `function.name` and send only matching tools
with `REQUIRED`. A missing, empty, or unknown `function.name` raises `ValueError`
before sending a request.

Anthropic `none` disables tools even when parallel calls are
disabled. A parallel restriction alone uses `auto`.

Anthropic forced tool choice: models matching `_NO_FORCED_TOOL_CHOICE_PREFIXES`
(Opus 5.5, Sonnet 5.5, Fable 5.1, Mythos 5.1, Fable 5.2, Mythos 5.2) reject `tool_choice` "any"/"tool"
with a 400; `_convert_tool_choice_to_anthropic()` sends "auto" instead and warns.
Add new model ids there when Anthropic ships more models with this restriction.

Anthropic sampling parameters: Claude 5 and newer (every family, matched by
generation in `_rejects_sampling_params()`, not by a prefix list) reject
`temperature` (any value other than 1.0) and `top_p` with a 400.
`_create_request_payload()` and `to_langchain()` send neither and call `_warn_dropped_sampling_params()`, which
warns about the value an older model would have received (`temperature`
clamped to 0-1, or `top_p` when `temperature` is `None`). A temperature that
clamps to 1.0 is not reported. Claude 4.x and older keep the temperature-wins
mutual-exclusivity rule.

**Provider implementations must:**

1. Add `tools`, `tool_choice`, `parallel_tool_calls` parameters to `chat_complete()` and `achat_complete()`
2. Implement `_convert_tools_to_*()` to convert Esperanto's `Tool` format to provider-specific format
3. Update `_normalize_response()` to extract `ToolCall` objects from responses
4. Handle tool result messages (role="tool" with tool_call_id)

**Format conversion examples:**

```python
# Esperanto unified format (input)
Tool(
    type="function",
    function=ToolFunction(
        name="get_weather",
        description="Get weather",
        parameters={"type": "object", "properties": {...}}
    )
)

# OpenAI format
{"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}

# Anthropic format
{"name": "...", "description": "...", "input_schema": {...}}

# Google format
{"function_declarations": [{"name": "...", "description": "...", "parameters": {...}}]}
```

**Tool call response normalization:**

```python
# All providers normalize to ToolCall objects
tool_calls = [
    ToolCall(
        id="call_abc123",
        type="function",
        function=FunctionCall(
            name="get_weather",
            arguments='{"location": "Tokyo"}'  # Always JSON string
        )
    )
]
```

**Provider-specific notes:**

- **OpenAI**: Native support, format matches closely
- **Anthropic**: Tool calls in content blocks as `tool_use`, tool results as `tool_result` in user message
- **Google**: No tool call IDs (Esperanto generates them), uses `functionCall` in parts
- **Groq/Mistral/Azure/etc**: OpenAI-compatible format

### Reasoning Models

Some providers (OpenAI o1, DeepSeek R1) have reasoning models with special constraints:

- Limited/no temperature control
- Different max_tokens behavior
- Reasoning traces in responses

Handle these models separately or with conditional logic based on model name.

OpenAI and OpenAI-compatible providers recognize `gpt-6`, `gpt-6-*`, and
`gpt-6.*` as reasoning models. They omit sampling parameters, convert the token
limit field, and preserve GPT-6 message roles instead of applying the legacy
system-to-user rewrite. In `to_langchain()`, keep explicit `None` sampling
values after `_clean_config()` so LangChain cannot fill sampling defaults.
The native default-850 omission and LangChain's configured-limit behavior remain
distinct. Offline regression coverage lives in `tests/providers/llm/test_openai_gpt6.py`.

Azure uses the same GPT-6 name boundaries on `deployment_name`, ignoring case.
Keep explicit `None` sampling values after cleaning LangChain kwargs for GPT-6
and preserve `temperature=1` for older reasoning deployments. For GPT-6,
LangChain prioritizes explicit `max_completion_tokens` over `max_tokens`,
then falls back to the non-default instance limit. See
`tests/providers/llm/test_azure_gpt6.py`.
