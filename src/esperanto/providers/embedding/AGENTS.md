# Embedding Model Providers

Embedding provider implementations for text-to-vector conversion.

## Files

- **`base.py`**: Abstract base class `EmbeddingModel` defining the interface
- **`openai.py`**: OpenAI embedding models (text-embedding-3-small/large, etc.)
- **`google.py`**: Google embedding models (text-embedding-004, etc.)
- **`azure.py`**: Azure OpenAI embedding models
- **`ollama.py`**: Local Ollama embedding models
- **`mistral.py`**: Mistral embedding models
- **`jina.py`**: Jina AI embedding models
- **`voyage.py`**: Voyage AI embedding models
- **`cohere.py`**: Cohere embedding models (native v2 API, input_type-aware, 96-text auto-batching)
- **`openrouter.py`**: OpenRouter embedding API
- **`vertex.py`**: Google Vertex AI embeddings
- **`transformers.py`**: Local HuggingFace transformers models (BERT, sentence-transformers, etc.)
- **`openai_compatible.py`**: Generic OpenAI-compatible embedding API

## Patterns

### Base Class Contract

All providers inherit from `EmbeddingModel` (`base.py`) and must:

1. **Implement abstract methods**:
   - `embed()`: Synchronous embedding generation
   - `aembed()`: Async embedding generation
   - `_get_models()`: Return list of available models
   - `_get_default_model()`: Return default model name
   - `provider` property: Return provider name string

2. **Override `__post_init__()`**:
   - Call `super().__post_init__()` first (extracts task-aware settings)
   - Set `api_key` from parameter or environment variable
   - Set `base_url` (use default if not provided)
   - Call `self._create_http_clients()` last (for API-based providers)

3. **Handle Advanced Features**:
   - Task-aware embeddings via `self.task_type` (EmbeddingTaskType enum)
   - Late chunking via `self.late_chunking` boolean. Transformers records actual chunk counts per input before batching. Never infer the mapping from text length.
   - Output dimensions via `self.output_dimensions`
   - Truncation control via `self.truncate_at_max_length`

### Task-Aware Embeddings

Providers handle `task_type` differently:

- **Native support** (Jina, Google, Vertex, Voyage, Cohere): Map the task to the API value in the request builder. Voyage and Cohere send it as `input_type`, and an explicit `input_type` wins
- **Prefix-based** (Transformers): Use `_apply_task_optimization()` to add prefixes like "query: " or "passage: "
- **No support** (others): `task_type` is left out of the request

Set `SUPPORTED_FEATURES` class attribute to list which features are supported:

```python
class JinaEmbeddingModel(EmbeddingModel):
    SUPPORTED_FEATURES = ["task_type", "late_chunking"]
```

If the provider supports `output_dimensions` and uses `_get_api_kwargs()`, set
`OUTPUT_DIMENSIONS_PARAM` to its request field name, such as `"dimensions"`.

### Task Type Conversion

Google uses different task names. Implement `_map_task_to_google_task()` or similar:

- Esperanto `RETRIEVAL_QUERY` → Google `RETRIEVAL_QUERY`
- Esperanto `RETRIEVAL_DOCUMENT` → Google `RETRIEVAL_DOCUMENT`
- Esperanto `SIMILARITY` → Google `SEMANTIC_SIMILARITY`

### Text Preprocessing

Base class provides:

- `_clean_text()`: Normalize spacing, remove extra punctuation (`base.py`)
- `_apply_task_optimization()`: Add task-specific prefixes (`base.py`)
- `_apply_late_chunking()`: Simple sentence-based chunking (`base.py`)

Providers with native support should override to skip preprocessing.

### Configuration Serialization

When passing config to APIs:

- Use `_serialize_config_for_api()` to convert enums to strings (`base.py`)
- Use `_filter_unsupported_params()` to remove features the provider doesn't support (`base.py`)
- Use `_get_api_kwargs()` to exclude client settings. Extend `EmbeddingModel.CLIENT_CONFIG_KEYS` with any provider-specific local options, as Azure does.

### HTTP Client Pattern

Same as LLM providers:

```python
def __post_init__(self):
    super().__post_init__()  # Extracts task_type, late_chunking, etc.
    self.api_key = self.api_key or os.getenv("PROVIDER_API_KEY")
    self.base_url = self.base_url or "https://api.provider.com/v1"
    self._create_http_clients()
```

### Local vs API Providers

- **API providers** (OpenAI, Jina, Voyage): Use httpx clients, make HTTP requests
- **Local providers** (Transformers, Ollama local): May use local libraries instead
  - Transformers: Uses HuggingFace `sentence-transformers` library
  - Ollama: Can use HTTP (if remote) or local client

### Batch Processing (standardized)

Embedding APIs cap how many texts one request may contain, so the base class
auto-batches. **Do not hand-roll a batch loop** — use the shared helper:

> Known exception to [D-024](../../../../decisions/D-024-shared-behaviour-in-base-class.md):
> D-024 rejects "a helper each provider must remember to call", and
> `_iter_embed_batches()` is such a helper today. Follow the current pattern
> below; moving the loop into the base class is discussed in
> [#398](https://github.com/lfnovo/esperanto/discussions/398).

1. Declare the provider's ceiling as a class attribute:
   ```python
   class MyEmbeddingModel(EmbeddingModel):
       MAX_BATCH_SIZE: ClassVar[int] = 2048  # 0 = no cap (send whole list)
   ```
2. Wrap the existing single-request body in `self._iter_embed_batches(texts)`:
   ```python
   def embed(self, texts: List[str], **kwargs) -> List[List[float]]:
       texts = [self._clean_text(t) for t in texts]
       results: List[List[float]] = []
       for batch in self._iter_embed_batches(texts):
           # build payload for `batch`, POST, parse
           results.extend(...)
       return results
   ```

The base class owns the policy:

- OpenAI-compatible embedding profiles can declare `max_embed_batch_size` to
  replace the adapter ceiling; when omitted, the ceiling remains 2048.
- `_get_embed_batch_size()` resolves the effective size — `MAX_BATCH_SIZE` by
  default, overridable via `config={"embed_batch_size": N}` (clamped to
  the effective ceiling with a `logging.debug`; `N <= 0` raises `ValueError`).
- `_iter_embed_batches(texts)` yields ordered slices; **empty input yields
  nothing** (zero API calls), so `embed([])` returns `[]`.
- `embed_batch_size` is stripped in `_get_api_kwargs()` — it is a client-side
  control and must never appear in the request body.

Per-provider ceilings: OpenAI/Azure/OpenAI-compatible/Jina 2048, Voyage 1000,
Cohere/OpenRouter 96, Mistral 64 (conservative — the reported bug fired at 220),
Google 250 and Vertex 25 (native `:batchEmbedContents` / multi-instance
`:predict`; Vertex is conservative because `:predict` also caps at 20k tokens),
Ollama 0 (passthrough). `transformers` keeps its own internal batching.

For OpenAI-style `data` rows, extend results with
`decode_embedding_batch(response.json(), len(batch), offset=len(results))`
from `esperanto.utils.embedding`. It checks the row count, restores input order
from batch-local indices when present and reports global vector error positions.
For Cohere's `embeddings.float` arrays, pass `offset=len(results)` to
`_parse_response` in both paths. Start enumeration at this offset when
calling `validate_and_decode_embedding` so errors refer to the original
input position even in a short final batch.

## Integration

- Imported by `factory.py` via `AIFactory._provider_modules["embedding"]`
- Uses types from `esperanto.common_types` (Model)
- Uses `EmbeddingTaskType` enum from `esperanto.common_types.task_type`
- Inherits `HttpConnectionMixin` from `esperanto.utils.connect` (which combines `TimeoutMixin` and `SSLMixin`)

## Gotchas

- **Task type extraction**: Base `__post_init__()` automatically extracts `task_type` from config and converts strings to enum
- **Task type string conversion**: Config may have `"retrieval.query"` (with dot) or `"retrieval_query"` (underscore) - base class handles both. Any other value raises `ValueError`
- **Feature filtering**: If a provider doesn't declare `SUPPORTED_FEATURES`, all advanced features are removed by `_filter_unsupported_params()`
- **Text cleaning**: Only apply if provider doesn't handle it - avoid double-processing
- **Empty texts**: Handle empty string lists gracefully (return empty list)
- **Dimension validation**: `output_dimensions` is passed through. The API reports an error if the model does not support it
- **API key optional**: Local providers (Transformers, local Ollama) don't need API keys
- **Model loading**: Transformers provider needs to download models on first use - handle this gracefully
- **Async implementation**: For local models (Transformers), don't spawn threads - use asyncio properly or run in executor
- **Deprecation warnings**: Use `_get_models()` internally (not `.models` property)
- **Azure API modes**: `azure.py` infers Azure's v1 GA API when `azure_endpoint` ends in `/openai/v1` (no config flag). v1 URL is `{endpoint}/embeddings`, versionless unless `api_version` is set (then `?api-version=` is appended); `api_version` is only required in classic mode (`{endpoint}/openai/deployments/{deployment}/embeddings?api-version=...`). The deployment is always sent as `model` in the body. See `docs/providers/azure.md`

## When Adding a New Provider

Follow the [add-a-provider checklist in CONTRIBUTING.md](../../../../CONTRIBUTING.md#checklist) for registration, model discovery, exports, tests and docs. What is specific to embedding providers:

- Inherit from `EmbeddingModel` (`esperanto.providers.embedding.base`)
- Declare `SUPPORTED_FEATURES` for the advanced features the provider supports, and `OUTPUT_DIMENSIONS_PARAM` if it accepts output dimensions
- Set `MAX_BATCH_SIZE` and send requests through `_iter_embed_batches()` (see Batch Processing above)

## Special Cases

### Transformers Provider

- Uses HuggingFace `sentence-transformers` library
- Downloads models to cache on first use
- Supports advanced features like late chunking natively
- Can run on GPU if available (check `device` parameter)
- Model names are HuggingFace model IDs (e.g., "sentence-transformers/all-MiniLM-L6-v2")

### OpenAI-Compatible Provider

- Generic provider for any OpenAI-compatible API
- Requires explicit `base_url` parameter
- Useful for self-hosted models (vLLM, text-embeddings-inference, etc.)
- Configure via environment variables with `OPENAI_COMPATIBLE_` prefix

### Advanced Feature Support

Check each implementation's `SUPPORTED_FEATURES`, request builder and preprocessing
methods before claiming support. The base `_filter_unsupported_params()` removes
advanced parameters that the provider does not declare; hosted API capabilities
alone do not prove that the Esperanto adapter forwards those parameters.

- Jina and Transformers declare `task_type`, `late_chunking`, `output_dimensions`
  and `truncate_at_max_length`.
- Google, Vertex, Voyage and Cohere declare `task_type` and `output_dimensions`.
- OpenAI, Azure, OpenRouter, OpenAI-compatible, Ollama and Mistral declare
  `output_dimensions`.

For other providers, inspect their implementation directly rather than assuming
native task support or prefix-based optimization. Providers can override the
base preprocessing and parameter-handling behavior.
