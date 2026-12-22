# Esperanto

Unified interface library for working with multiple AI models (LLM, embedding, reranking, speech-to-text, text-to-speech) from different providers.

## Core Value Proposition

Esperanto provides a **consistent, provider-agnostic interface** for AI models. Users can switch providers by changing one parameter, with identical code otherwise.

**Key principle**: Consistency across providers is the main value proposition. When adding features, maintain interface uniformity.

## Project Structure

```
esperanto/
├── src/esperanto/
│   ├── __init__.py                 # Public API exports
│   ├── factory.py                  # AIFactory for creating provider instances
│   ├── model_discovery.py          # Static model discovery system
│   ├── providers/                  # Provider implementations
│   │   ├── llm/                    # Language model providers
│   │   ├── embedding/              # Embedding providers
│   │   ├── reranker/               # Reranker providers
│   │   ├── stt/                    # Speech-to-text providers
│   │   └── tts/                    # Text-to-speech providers
│   ├── common_types/               # Shared type definitions
│   └── utils/                      # Cross-cutting utilities
└── tests/                          # Test suite

See detailed documentation in subdirectory AGENTS.md files.
```

## Module Documentation

- **[src/esperanto/providers/](src/esperanto/providers/AGENTS.md)**: All provider implementations
  - **[llm/](src/esperanto/providers/llm/AGENTS.md)**: Language models
  - **[embedding/](src/esperanto/providers/embedding/AGENTS.md)**: Embedding models
  - **[reranker/](src/esperanto/providers/reranker/AGENTS.md)**: Reranking models
  - **[stt/](src/esperanto/providers/stt/AGENTS.md)**: Speech-to-text
  - **[tts/](src/esperanto/providers/tts/AGENTS.md)**: Text-to-speech
- **[src/esperanto/common_types/](src/esperanto/common_types/AGENTS.md)**: Response types and models
- **[src/esperanto/utils/](src/esperanto/utils/AGENTS.md)**: Timeout, SSL, caching utilities

## Key Files

### factory.py

Central factory for creating provider instances:

- `AIFactory.create_language()`: Create LLM provider
- `AIFactory.create_embedding()`: Create embedding provider
- `AIFactory.create_reranker()`: Create reranker provider
- `AIFactory.create_speech_to_text()`: Create STT provider
- `AIFactory.create_text_to_speech()`: Create TTS provider
- `AIFactory.get_provider_models()`: Static model discovery (no instance needed)

**Registration**: Provider classes are registered in `_provider_modules` by type and name; profiles in `BUILTIN_PROFILES` (`providers/llm/profiles.py`) are merged in for every modality they declare.

### model_discovery.py

Static model discovery system:

- `PROVIDER_MODELS_REGISTRY`: Maps provider names to discovery functions
- Discovery functions return `List[Model]` without creating provider instances
- Results cached with `ModelCache` (1 hour TTL)

### __init__.py

Public API surface:

- Exports `AIFactory` (primary interface)
- Exports base classes (`LanguageModel`, `EmbeddingModel`, etc.)
- Conditionally imports provider classes (handles missing dependencies)

## Architecture Patterns

### Provider Pattern

All providers follow consistent architecture:

1. **Base class** defines interface (abstract methods)
2. **Provider implementations** inherit and implement interface
3. **Factory registration** makes provider discoverable
4. **Common response types** ensure consistency

### Configuration Priority

Three-tier configuration system (highest to lowest):

1. **Config dict**: `config={"timeout": 120}`
2. **Environment variables**: `ESPERANTO_LLM_TIMEOUT=90`
3. **Defaults**: Provider type defaults

### Mixin Composition

Providers inherit functionality via mixins:

- `TimeoutMixin`: Configurable HTTP timeouts
- `SSLMixin`: Configurable SSL verification
- `HttpConnectionMixin`: Combines both and lazily creates httpx clients
- Base class (e.g., `LanguageModel`): Provider-specific interface
- Provider implementation: Actual API integration

## Adding a New Provider

The steps live in one place: the [add-a-provider checklist in CONTRIBUTING.md](CONTRIBUTING.md#checklist). It covers both paths:

- **Profile** (most OpenAI-compatible endpoints): config in `BUILTIN_PROFILES`, no class. See [Profiles in `llm/AGENTS.md`](src/esperanto/providers/llm/AGENTS.md#profiles).
- **Class** (an API a profile cannot express): read the base class for the model type and 2-3 sibling providers first; the provider-type guides below describe the patterns.

**Critical pattern** for a class - `__post_init__()`:

```python
def __post_init__(self):
    super().__post_init__()  # ALWAYS call first
    self.api_key = self.api_key or os.getenv("PROVIDER_API_KEY")
    self.base_url = self.base_url or "https://api.provider.com/v1"
    self._create_http_clients()  # ALWAYS call last
```

## Integration Points

### AIFactory ↔ Providers

Factory resolves the class for a provider name from its module path via `_import_provider_class()` when a model is created, and raises a helpful error for a missing package.

Note: `import esperanto` itself currently imports the provider modules eagerly (`src/esperanto/__init__.py` imports each provider class inside a try/except), so the factory's import is not what keeps startup light. Making the package import lazy is tracked in [#378](https://github.com/lfnovo/esperanto/issues/378).

### Providers ↔ Common Types

All providers convert API responses to Esperanto's common types:

- Language: `ChatCompletion` / `ChatCompletionChunk`
- Language (tools): `Tool`, `ToolFunction`, `ToolCall`, `FunctionCall`
- Embedding: `List[List[float]]`
- Reranker: `RerankResponse`
- STT: `TranscriptionResponse`
- TTS: `AudioResponse`

### Tool Calling

Esperanto provides unified tool/function calling across all LLM providers:

```python
from esperanto import AIFactory
from esperanto.common_types import Tool, ToolFunction

# Define tools once - works with any provider
tools = [
    Tool(
        type="function",
        function=ToolFunction(
            name="get_weather",
            description="Get weather for a city",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        )
    )
]

# Use with any provider - identical code
model = AIFactory.create_language("openai", "gpt-4o")  # or "anthropic", "google", etc.
response = model.chat_complete(messages, tools=tools)

# Tool calls in response
if response.choices[0].message.tool_calls:
    for tc in response.choices[0].message.tool_calls:
        print(f"{tc.function.name}: {tc.function.arguments}")
```

See [docs/features/tool-calling.md](docs/features/tool-calling.md) for full documentation.

### Providers ↔ Utils

All providers use utility mixins:

- `HttpConnectionMixin._create_http_clients()` to initialize client state; lazily created default clients use the configured timeout and SSL settings
- `TimeoutMixin._get_timeout()` for HTTP timeout configuration
- `SSLMixin._get_ssl_verify()` for SSL verification settings
- `ModelCache` for caching model lists (via model_discovery)

## Gotchas

### Adding Providers

- **Consistency is key**: Look at existing providers before implementing
- **Base class inspection**: Always check the base class for the provider type
- **Super call order**: `super().__post_init__()` must be called **first**
- **Client creation timing**: `_create_http_clients()` must be called **last** (needs api_key, base_url)
- **Factory registration**: Provider won't work until added to `factory._provider_modules`
- **Optional dependencies**: Don't make Esperanto depend on all provider SDKs - handle ImportError

### Interface Consistency

- **Method signatures**: Must match base class exactly (don't add required params)
- **Return types**: Must use common types (don't return provider-specific objects)
- **Error handling**: Raise `RuntimeError` for API errors, `ValueError` for validation
- **Response normalization**: Always convert provider responses to Esperanto types

### Testing

- **Test after writing**: `make test` to verify functionality
- **Check all providers**: Changes to base classes affect all providers
- **Integration tests**: Test provider switching (same code, different provider)

### API Keys

- **Environment variables**: Follow pattern `{PROVIDER}_API_KEY` (all caps)
- **Validation**: Always check for None in `__post_init__` and raise helpful ValueError
- **Security**: Never log API keys or include in error messages

### Documentation

- **User docs**: Update `docs/providers/{provider}.md` for human users
- **AI docs**: Keep AGENTS.md files updated for AI context (this file structure)
- **Consistency**: Documentation should reflect actual implementation

## Development Workflow

1. **Before implementing**: Read relevant base class + 2-3 provider examples
2. **During implementation**: Follow patterns exactly, check tests frequently
3. **After implementation**: Run the default offline suite and update docs
4. **Before committing**: Ensure tests pass, check consistency with sibling providers

## Common Commands

- **Run the default offline suite**: `make test`
- **Run specific test**: `uv run pytest tests/providers/llm/test_openai_provider.py -v`
- **Release tests** call live APIs with provider credentials and can incur charges. Exclude them from automated validation.
- **Validate package artifacts**: `make package-check`
- **Check types**: `uv run mypy src/esperanto`
- **Fix lint issues**: `uv run ruff check . --fix`

## For Automated Agents

If you are an automated coding agent (harny, Claude Code in headless mode, etc.) running against this repo, read this section before deciding what to validate.

### Validator command

The single command to confirm a change is acceptable:

```bash
uv sync --locked --all-extras && make test
```

This runs all tests outside `tests/integration` except `release` and `hf_model`,
including root-level tests. The pytest summary reports the current count and
runtime. To reproduce [CI coverage](CONTRIBUTING.md#ci-scope), run
`make test PYTEST_ARGS="--cov=esperanto --cov-report=term-missing --cov-fail-under=79"`.

Only `127.0.0.1` and Unix sockets are allowed. Use `monkeypatch` for environment
changes. Tests that require Hugging Face weights use `@pytest.mark.hf_model`
and run separately with `uv run pytest tests/providers -m hf_model`.

For a stricter local check that mirrors CI, also run:

```bash
uv run ruff check .
uv run mypy src/esperanto
```

Both are clean on `main` and gated on every PR by `.github/workflows/lint.yml`. If you introduce a new ruff or mypy error, fix it before opening the PR.

### Integration tests

`tests/integration/` requires real provider API keys and external network. Always exclude from automated runs unless the user has explicitly set up credentials and asked for it.

### Release tests

Real-API tests live in `tests/integration/` and are gated by the `release` pytest marker. Run them with:

```bash
uv run pytest -m release
```

These tests cost real money (they make actual API calls to provider endpoints) and require provider keys set in a `.env` file at the repo root. CI does not run them — they are a local-only ritual intended to be executed by a maintainer before publishing a release. Never include them in automated agent validation runs.

### Other notes

- The `notebooks/` directory is local-only (gitignored). If you see modifications there, leave them alone — they aren't part of the project.
- Do not commit `.env`, `google-credentials.json`, or any other credential file. The `.gitignore` covers the common cases but always double-check before staging.

## Critical Principles

The design decisions in [`decisions/`](decisions/) are the authority (index: [`decisions/INDEX.md`](decisions/INDEX.md)). When documents disagree, the order is: an active decision file > [ARCHITECTURE.md](ARCHITECTURE.md) > every other document (this file, `CONTRIBUTING.md`, `docs/`). Fix the lower document when you find a contradiction.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design principles. The key rules:

1. **Provider Parity**: New features MUST work across all (or most) providers. Partial implementations are not acceptable — they break the core promise of a provider-agnostic interface.
2. **Consistency > Features**: If a feature can't be consistent across providers, reconsider. We'd rather ship later with full support than early with partial support.
3. **Interface First**: Design interfaces before implementing providers.
4. **Provider Tiers**: Not every provider needs its own class. OpenAI-compatible providers should be profiles (see [Profiles](src/esperanto/providers/llm/AGENTS.md#profiles)) unless they have fundamentally different APIs. See ARCHITECTURE.md for tier definitions.
5. **Test Driven**: Write tests as you implement, run frequently. Every feature must be tested across all affected providers.
6. **Documentation**: Keep both human and AI docs in sync with code.

## Maintainer workflows

Maintainer profile lives in `.maintainer/`; do not run release, triage or discussions workflows without it.
