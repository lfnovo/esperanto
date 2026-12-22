# Language Model Providers

Language model (LLM) provider implementations for chat completion APIs.

## Files

- **`base.py`**: Abstract base class `LanguageModel` defining the interface all providers must implement
- **`openai.py`**: OpenAI models (including reasoning models)
- **`anthropic.py`**: Anthropic Claude models (native Messages API)
- **`google.py`**: Google Gemini models
- **`gemini_format.py`**: Shared Google and Vertex message mapping, tool conversion, generation settings and normalization. Only Google uses the SSE parsers. Vertex emits one chunk from the complete response. Keep auth and transport in each provider. Test shared changes in `test_gemini_format.py`.
- **`azure.py`**: Azure OpenAI Service integration
- **`ollama.py`**: Local Ollama models
- **`groq.py`**: Groq inference API
- **`mistral.py`**: Mistral AI models
- **`deepseek.py`**, **`xai.py`**: Deprecated shims kept for backwards compatibility. `deepseek` and `xai` are served by built-in profiles (see Profiles below)
- **`perplexity.py`**: Perplexity AI models
- **`openrouter.py`**: OpenRouter unified API
- **`vertex.py`**: Google Vertex AI
- **`cohere.py`**: Cohere models (native v2 chat API, documents/citations passthrough)
- **`openai_compatible.py`**: Generic OpenAI-compatible API provider (for custom endpoints)
- **`profiles.py`**: `OpenAICompatibleProfile` and `BUILTIN_PROFILES` — config-driven providers built on the OpenAI-compatible provider (see Profiles below)
- **`structured_output.py`**: Shared structured-output machinery (see Structured Output below)

## Profiles

Most OpenAI-compatible endpoints need no class of their own. A profile is a
frozen `OpenAICompatibleProfile` dataclass in `profiles.py`; the factory turns
it into the matching `OpenAICompatible*Model` for each modality it declares.
Built-in profiles live in `BUILTIN_PROFILES` (for example `deepseek`, `xai`,
`siliconflow`, `minimax`); read that dict for the current list instead of
keeping a copy here.

Fields that matter most:

- `name`, `base_url`, `api_key_env` (and optional `base_url_env`): how the
  provider is addressed and configured
- `capabilities`: the modalities the profile serves (`language`, `embedding`,
  `speech_to_text`, `text_to_speech`; default `{"language"}`). Requesting
  another modality raises `ProviderCapabilityError`, so the matrix stays honest
- `default_models`: default model per modality, e.g.
  `{"language": "deepseek-chat"}`. A modality without an entry has no default
  and the caller must pass a model name. `default_model=` is a deprecated alias
  for `default_models["language"]`
- `supports_response_format`, `model_prefix_filter`, `owned_by`,
  `display_name`, `requires_api_key`, `max_embed_batch_size`: per-endpoint quirks

Users register their own at runtime with
`AIFactory.register_openai_compatible_profile()`.

**Profile or class?** Use a profile when the endpoint speaks the OpenAI wire
format and its differences fit the fields above. Write a class only when the
API is fundamentally different (request or response shape, auth, streaming
protocol). See [D-007](../../../../decisions/D-007-provider-tiers.md) and
[D-008](../../../../decisions/D-008-prefer-openai-compatible.md).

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
- Use helper methods like `_normalize_response()` and `_normalize_chunk()`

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

Streaming is handled differently by provider:

- **OpenAI-style**: SSE (Server-Sent Events) with `data: {...}` format
- **Anthropic**: Custom streaming format with event types
- All convert to unified `ChatCompletionChunk` format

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

Follow the [add-a-provider checklist in CONTRIBUTING.md](../../../../CONTRIBUTING.md#checklist) for registration, model discovery, exports, tests and docs. What is specific to language model providers:

- Inherit from `LanguageModel` (`esperanto.providers.llm.base`); check first whether a profile is enough (see Profiles above)
- Write response normalization helpers (`_normalize_response()`, `_normalize_chunk()`) that return `ChatCompletion` / `ChatCompletionChunk`
- Support `tools`, `tool_choice` and `parallel_tool_calls`, structured output and streaming as described above
- Implement `to_langchain()`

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
