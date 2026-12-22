# Providers

AI model provider implementations organized by capability type.

## Submodules

- **[llm/](llm/AGENTS.md)**: Language model providers (chat completion, text generation)
- **[embedding/](embedding/AGENTS.md)**: Embedding providers (text-to-vector conversion)
- **[reranker/](reranker/AGENTS.md)**: Reranker providers (relevance-based document ranking)
- **[stt/](stt/AGENTS.md)**: Speech-to-text providers (audio transcription)
- **[tts/](tts/AGENTS.md)**: Text-to-speech providers (audio generation)

## Architecture

All provider types follow a consistent pattern:

1. **Base class** in each subdirectory defines the interface
2. **Provider implementations** inherit from base and implement required methods
3. **Registration** happens in `factory.py` for discovery
4. **Consistent error handling** and configuration management

## Common Patterns Across All Provider Types

### Inheritance Hierarchy

```
TimeoutMixin, SSLMixin
    └── HttpConnectionMixin (utils/connect.py)
        └── BaseModel (e.g., LanguageModel, EmbeddingModel)
            └── ProviderImplementation (e.g., OpenAILanguageModel)
```

All provider base classes inherit from `HttpConnectionMixin`, which combines:

- `TimeoutMixin`: Provides configurable HTTP timeouts
- `SSLMixin`: Provides configurable SSL verification

### Configuration Pattern

Every provider follows this `__post_init__()` pattern:

```python
def __post_init__(self):
    super().__post_init__()  # Initialize _config and extract params
    self.api_key = self.api_key or os.getenv("PROVIDER_API_KEY")
    self.base_url = self.base_url or "https://api.provider.com/v1"
    self._create_http_clients()  # Last step - initializes client state
```

### HTTP Client Creation

All providers use httpx for HTTP requests:

- `self.client`: Synchronous httpx.Client
- `self.async_client`: Async httpx.AsyncClient
- Default clients are configured with timeout and SSL settings from mixins
- Default clients are created on first access after `_create_http_clients()` initializes state in `HttpConnectionMixin` (`utils/connect.py`); injected clients keep their own settings

### Model Discovery

All providers implement:

- `_get_models()`: Internal method returning `List[Model]`
- `_get_default_model()`: Returns default model name as string
- `.models` property: Deprecated, emits warning, calls `_get_models()`

Use `AIFactory.get_provider_models(provider_name)` instead of `.models`.

### Error Handling Convention

Providers raise `RuntimeError` for API errors:

```python
try:
    response.raise_for_status()
except httpx.HTTPStatusError as e:
    raise RuntimeError(f"{Provider} API error: {e.response.text}")
```

### LangChain Integration

`to_langchain()` is implemented by every language provider, by the Cohere
embedding provider and by the reranker providers (the reranker base class
defines it):

- `to_langchain()`: Converts to LangChain-compatible model
- Handles optional LangChain dependency gracefully
- Raises `ImportError` if LangChain not installed

## Integration with Factory

The `AIFactory` class in `factory.py` provides the unified interface:

- Maintains `_provider_modules` dict mapping provider names to module paths, and merges in the OpenAI-compatible profiles (`llm/profiles.py`) for each modality they declare
- Resolves the provider class from its module path when a model is created (`_import_provider_class()`)
- Provides `create_language()`, `create_embedding()`, etc. factory methods
- Provides `get_provider_models()` for static model discovery

Provider registration format:

```python
_provider_modules = {
    "language": {
        "openai": "esperanto.providers.llm.openai:OpenAILanguageModel",
        ...
    },
    "embedding": {
        "openai": "esperanto.providers.embedding.openai:OpenAIEmbeddingModel",
        ...
    },
    ...
}
```

## Gotchas

- **Import time**: `import esperanto` currently imports every provider module eagerly through `src/esperanto/__init__.py` (each inside a try/except); a lazy package import is tracked in [#378](https://github.com/lfnovo/esperanto/issues/378)
- **Environment variables**: Follow pattern `{PROVIDER}_API_KEY` (all caps)
- **Base URL trailing slashes**: Strip them to avoid `//` in URLs
- **API key validation**: Always validate in `__post_init__` and raise helpful ValueError
- **Config dict**: Base `__post_init__()` initializes `_config` - always call `super().__post_init__()` first
- **Client creation timing**: Call `_create_http_clients()` last (requires api_key and base_url)
- **Provider name**: Must match key in `factory._provider_modules`
- **Optional imports**: Make provider imports optional in `src/esperanto/__init__.py` to handle missing dependencies
- **Adding a provider**: follow the [checklist in CONTRIBUTING.md](../../../CONTRIBUTING.md#checklist)

## When Adding a New Provider Type

If adding an entirely new provider type (not just a new provider for existing type):

1. Create new directory under `src/esperanto/providers/{type}/`
2. Create `base.py` with abstract base class
3. Implement base class inheriting from `HttpConnectionMixin` (`utils/connect.py`), which brings `TimeoutMixin`, `SSLMixin` and `_create_http_clients()`
4. Define required abstract methods
5. Create `__init__.py` exporting base class
6. Add provider implementations
7. Add to `factory._provider_modules` with new type key
8. Add `create_{type}()` method to `AIFactory`
9. Create AGENTS.md for the new directory
10. Update this file to reference new subdirectory
