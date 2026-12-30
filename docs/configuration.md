# Configuration Guide

This guide covers all configuration options for Esperanto, including environment variables, parameters, and best practices.

## Environment Variables

Esperanto uses environment variables for API keys and provider configuration. The complete reference is in `.env.example` at the project root.

### Quick Setup

```bash
# Copy example file
cp .env.example .env

# Edit with your credentials
nano .env
```

### Using Environment Variables

**Option 1: Export in shell**
```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

**Option 2: .env file with python-dotenv**
```python
from dotenv import load_dotenv
load_dotenv()

# Now Esperanto can access the variables
from esperanto.factory import AIFactory
model = AIFactory.create_language("openai", "gpt-4")
```

**Option 3: Direct configuration (not recommended for production)**
```python
model = AIFactory.create_language(
    "openai", "gpt-4",
    config={"api_key": "sk-..."}
)
```

## Provider Configuration

Use `config=` for provider options. Public instance fields such as `temperature`
can be set this way. Keys matching methods, properties or private attributes
do not replace those members. The language, embedding and reranker bases
ignore `_config=` and warn about its removal in 3.0.

Embedding requests keep client options such as `timeout`, `verify_ssl`,
`ssl_ca_bundle` and `embed_batch_size` out of the JSON body. Azure also keeps
`azure_endpoint` and `api_version` in the URL configuration. Other options may
be forwarded to the provider, so only include supported request parameters.

### Cloud API Providers

#### OpenAI
```bash
OPENAI_API_KEY=sk-...
```

```python
model = AIFactory.create_language("openai", "gpt-4", config={
    "api_key": "sk-...",  # Or from env var
    "organization": "org-...",  # Optional
    "base_url": "https://api.openai.com/v1",  # Optional custom endpoint
    "temperature": 0.7,
    "max_tokens": 1000,
    "timeout": 60.0
})
```

→ **[Full OpenAI Setup Guide](./providers/openai.md)**

#### Anthropic
```bash
ANTHROPIC_API_KEY=sk-ant-...
```

```python
model = AIFactory.create_language("anthropic", "claude-sonnet-5", config={
    "api_key": "sk-ant-...",  # Or from env var
    "temperature": 0.7,  # Not sent to Claude 5+ (dropped with a warning)
    "max_tokens": 1000,
    "timeout": 60.0
})
```

→ **[Full Anthropic Setup Guide](./providers/anthropic.md)**

#### Google (GenAI)
```bash
GOOGLE_API_KEY=...
# Optional: Override base URL
GEMINI_API_BASE_URL=https://generativelanguage.googleapis.com
```

```python
model = AIFactory.create_language("google", "gemini-3.5-flash-lite", config={
    "api_key": "...",  # Or from env var
    "timeout": 60.0
})
```

→ **[Full Google Setup Guide](./providers/google.md)**

#### Groq
```bash
GROQ_API_KEY=...
```

→ **[Full Groq Setup Guide](./providers/groq.md)**

#### Mistral
```bash
MISTRAL_API_KEY=...
```

→ **[Full Mistral Setup Guide](./providers/mistral.md)**

#### DeepSeek
```bash
DEEPSEEK_API_KEY=...
```

→ **[Full DeepSeek Setup Guide](./providers/deepseek.md)**

#### SiliconFlow
```bash
SILICONFLOW_API_KEY=...
# Optional: use the China endpoint instead of the default global endpoint
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
```

```python
from esperanto.factory import AIFactory

# Default global endpoint: https://api.siliconflow.com/v1
model = AIFactory.create_language("siliconflow", "deepseek-ai/DeepSeek-V3.1-Terminus")

# China endpoint override
model = AIFactory.create_language(
    "siliconflow",
    "deepseek-ai/DeepSeek-V3.1-Terminus",
    config={"base_url": "https://api.siliconflow.cn/v1"},
)
```

→ **[Full SiliconFlow Setup Guide](./providers/siliconflow.md)**

#### Eden AI
```bash
EDENAI_API_KEY=...
# Optional: use the EU endpoint instead of the default one
# EDENAI_BASE_URL=https://api.eu.edenai.run/v3
```

Eden AI exposes two endpoints on the same API surface and with the same key: the
default `https://api.edenai.run/v3` and `https://api.eu.edenai.run/v3`, which Eden
AI documents as keeping inference inside the EU
([governance](https://www.edenai.co/docs/v3/data-governance/eu-endpoint)). Each has
its own catalog, so pass a model `id` from the listing of the endpoint you use.

```python
from esperanto.factory import AIFactory

# Default endpoint: https://api.edenai.run/v3
model = AIFactory.create_language("edenai", "gpt-5.5")

# EU endpoint override
model = AIFactory.create_language(
    "edenai",
    "mistral-large-latest",
    config={"base_url": "https://api.eu.edenai.run/v3"},
)

# Embeddings resolve under the same profile
embedder = AIFactory.create_embedding("edenai", "mistral-embed")
```

→ **[Full Eden AI Setup Guide](./providers/edenai.md)**

#### Perplexity
```bash
PERPLEXITY_API_KEY=...
```

→ **[Full Perplexity Setup Guide](./providers/perplexity.md)**

#### xAI
```bash
XAI_API_KEY=...
```

→ **[Full xAI Setup Guide](./providers/xai.md)**

#### DashScope (Qwen)
```bash
DASHSCOPE_API_KEY=...
```

→ **[Full DashScope Setup Guide](./providers/dashscope.md)**

#### MiniMax

> [!IMPORTANT]
> MiniMax keys are region-specific. Use `api.minimax.cn` for mainland China
> keys and `api.minimax.io` for international keys. A region mismatch is
> returned by MiniMax as `invalid api key`.

```bash
MINIMAX_API_KEY=...
# International endpoint (default)
MINIMAX_BASE_URL=https://api.minimax.io/v1

# Mainland China endpoint (keys are region-specific; legacy api.minimaxi.com also works)
MINIMAX_BASE_URL=https://api.minimax.cn/v1
```

→ **[Full MiniMax Setup Guide](./providers/minimax.md)**

#### Novita
```bash
NOVITA_API_KEY=...
```

→ **[Full Novita Setup Guide](./providers/novita.md)**

#### Z.ai
```bash
ZAI_API_KEY=...
```

→ **[Full Z.ai Setup Guide](./providers/zai.md)**

#### OpenRouter
```bash
OPENROUTER_API_KEY=...
```

→ **[Full OpenRouter Setup Guide](./providers/openrouter.md)**

#### PayPerQ (PPQ)
```bash
PPQ_API_KEY=...
```

→ **[Full PayPerQ Setup Guide](./providers/ppq.md)**

#### Jina
```bash
JINA_API_KEY=...
```

→ **[Full Jina Setup Guide](./providers/jina.md)**

#### Voyage
```bash
VOYAGE_API_KEY=...
```

→ **[Full Voyage Setup Guide](./providers/voyage.md)**

#### Cohere
```bash
COHERE_API_KEY=...
```

→ **[Full Cohere Setup Guide](./providers/cohere.md)**

#### ElevenLabs
```bash
ELEVENLABS_API_KEY=...
```

→ **[Full ElevenLabs Setup Guide](./providers/elevenlabs.md)**

#### Deepgram
```bash
DEEPGRAM_API_KEY=...
```

→ **[Full Deepgram Setup Guide](./providers/deepgram.md)**

### Enterprise Providers

#### Azure OpenAI

**Generic configuration (works for all modalities):**
```bash
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_OPENAI_API_VERSION=2024-02-01
```

**v1 GA API (no `api-version` needed):** end the endpoint with `/openai/v1`.
```bash
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/openai/v1
```

**Modality-specific configuration (takes precedence):**
```bash
# For LLM
AZURE_OPENAI_API_KEY_LLM=...
AZURE_OPENAI_ENDPOINT_LLM=...
AZURE_OPENAI_API_VERSION_LLM=...

# For Embeddings
AZURE_OPENAI_API_KEY_EMBEDDING=...
AZURE_OPENAI_ENDPOINT_EMBEDDING=...
AZURE_OPENAI_API_VERSION_EMBEDDING=...

# For Speech-to-Text
AZURE_OPENAI_API_KEY_STT=...
AZURE_OPENAI_ENDPOINT_STT=...
AZURE_OPENAI_API_VERSION_STT=...

# For Text-to-Speech
AZURE_OPENAI_API_KEY_TTS=...
AZURE_OPENAI_ENDPOINT_TTS=...
AZURE_OPENAI_API_VERSION_TTS=...
```

**Priority order:**
1. Modality-specific variables (highest)
2. Generic variables
3. Legacy variables (backward compatibility)

→ **[Full Azure Setup Guide](./providers/azure.md)**

#### Vertex AI

```bash
VERTEX_PROJECT=your-gcp-project-id
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
# Optional: language models default to global, embeddings to us-central1
# VERTEX_LOCATION=global
```

→ **[Full Vertex AI Setup Guide](./providers/vertex.md)**

### Local/Self-Hosted Providers

#### Ollama

```bash
OLLAMA_BASE_URL=http://localhost:11434
```

No API key needed. Requires Ollama installed locally.

→ **[Full Ollama Setup Guide](./providers/ollama.md)**

#### Transformers

```bash
# Optional: HuggingFace token for private/gated models
HF_TOKEN=...
```

No API key needed. Models downloaded from HuggingFace.

→ **[Full Transformers Setup Guide](./providers/transformers.md)**

#### oMLX

```bash
OMLX_API_BASE=http://localhost:11435/v1
```

No API key needed. Requires a running oMLX server.

→ **[Full oMLX Setup Guide](./providers/omlx.md)**

#### OpenAI-Compatible

**Generic configuration (works for all modalities):**
```bash
OPENAI_COMPATIBLE_BASE_URL=http://localhost:1234/v1
OPENAI_COMPATIBLE_API_KEY=...  # Optional, depends on endpoint
```

**Modality-specific configuration:**
```bash
# For LLM
OPENAI_COMPATIBLE_BASE_URL_LLM=http://localhost:1234/v1
OPENAI_COMPATIBLE_API_KEY_LLM=...

# For Embeddings
OPENAI_COMPATIBLE_BASE_URL_EMBEDDING=http://localhost:8080/v1
OPENAI_COMPATIBLE_API_KEY_EMBEDDING=...

# For Speech-to-Text
OPENAI_COMPATIBLE_BASE_URL_STT=http://localhost:9000/v1
OPENAI_COMPATIBLE_API_KEY_STT=...

# For Text-to-Speech
OPENAI_COMPATIBLE_BASE_URL_TTS=http://localhost:7000/v1
OPENAI_COMPATIBLE_API_KEY_TTS=...
```

**Use cases:**
- LM Studio (local LLM server)
- vLLM (high-performance inference)
- Local Ollama with OpenAI compatibility
- Custom OpenAI-compatible endpoints

→ **[Full OpenAI-Compatible Setup Guide](./providers/openai-compatible.md)**

## Timeout Configuration

Control request timeouts globally or per-provider-type.

### Default Timeouts

- **LLM, Embedding, Reranking:** 60 seconds (`openai-compatible` embedding: 120)
- **Speech-to-Text, Text-to-Speech:** 300 seconds (5 minutes)

### Global Timeout Configuration

Set via environment variables:

```bash
# Override defaults for all providers
ESPERANTO_LLM_TIMEOUT=90           # 90 seconds for LLMs
ESPERANTO_EMBEDDING_TIMEOUT=120    # 2 minutes for embeddings
ESPERANTO_RERANKER_TIMEOUT=75      # 75 seconds for rerankers
ESPERANTO_STT_TIMEOUT=600          # 10 minutes for STT
ESPERANTO_TTS_TIMEOUT=400          # 6.5 minutes for TTS
```

### Per-Instance Configuration

Override via config parameter:

```python
# Via config dictionary (highest priority)
model = AIFactory.create_language(
    "openai", "gpt-4",
    config={"timeout": 120.0}  # 2 minutes
)

# For TTS, also via direct parameter
speaker = AIFactory.create_text_to_speech(
    "elevenlabs",
    timeout=600.0  # 10 minutes
)
```

### Priority Order

1. **Config parameter** (highest priority)
2. **Environment variable** (`ESPERANTO_*_TIMEOUT`)
3. **Provider type default** (60s or 300s)

→ **[Full Timeout Configuration Guide](./advanced/timeout-configuration.md)**

## SSL Verification Configuration

Configure SSL certificate verification for providers using HTTPS connections. This is useful when connecting to local services with self-signed certificates.

### Default Behavior

SSL verification is **enabled by default** for security. All HTTPS connections verify SSL certificates using the system's certificate store.

### Disabling SSL Verification

> **Security Warning:** Disabling SSL verification exposes you to man-in-the-middle attacks. Only disable for development/testing with local services.

**Via environment variable:**

```bash
ESPERANTO_SSL_VERIFY=false
```

**Via config parameter:**

```python
model = AIFactory.create_language(
    "ollama", "llama3",
    config={"verify_ssl": False}
)
```

### Using Custom CA Certificates

For self-signed certificates, the **recommended** approach is to specify a custom CA bundle instead of disabling verification:

**Via environment variable:**

```bash
ESPERANTO_SSL_CA_BUNDLE=/path/to/ca-bundle.pem
```

**Via config parameter:**

```python
model = AIFactory.create_language(
    "ollama", "llama3",
    config={"ssl_ca_bundle": "/path/to/ca-bundle.pem"}
)
```

### Priority Order

1. **Config parameter** `ssl_ca_bundle` (highest priority)
2. **Config parameter** `verify_ssl`
3. **Environment variable** `ESPERANTO_SSL_CA_BUNDLE`
4. **Environment variable** `ESPERANTO_SSL_VERIFY`
5. **Default** `True` (SSL verification enabled)

### Common Use Cases

**Local Ollama with reverse proxy (self-signed cert):**

```python
# Option 1: Disable verification (development only)
model = AIFactory.create_language(
    "ollama", "llama3",
    config={
        "base_url": "https://localhost:8443",
        "verify_ssl": False
    }
)

# Option 2: Use custom CA bundle (recommended)
model = AIFactory.create_language(
    "ollama", "llama3",
    config={
        "base_url": "https://localhost:8443",
        "ssl_ca_bundle": "/etc/ssl/certs/my-ca.pem"
    }
)
```

**LM Studio behind Caddy proxy:**

```bash
# In .env
OPENAI_COMPATIBLE_BASE_URL=https://lmstudio.local
ESPERANTO_SSL_CA_BUNDLE=/path/to/caddy-ca.pem
```

```python
model = AIFactory.create_language("openai-compatible", "my-model")
```

### SSL Configuration Applies To

All provider types that use HTTP clients:
- Language Models (LLM)
- Embedding Models
- Speech-to-Text (STT)
- Text-to-Speech (TTS)
- Rerankers

## Proxy Configuration

Esperanto uses the standard HTTP proxy environment variables supported by most tools and libraries. Proxy configuration is handled automatically by the underlying httpx library.

### Environment Variables

```bash
# HTTP proxy (for http:// requests)
HTTP_PROXY=http://proxy.example.com:8080
http_proxy=http://proxy.example.com:8080

# HTTPS proxy (for https:// requests)
HTTPS_PROXY=http://proxy.example.com:8080
https_proxy=http://proxy.example.com:8080

# Hosts to bypass proxy (comma-separated)
NO_PROXY=localhost,127.0.0.1,.internal.com
no_proxy=localhost,127.0.0.1,.internal.com
```

Both uppercase and lowercase versions are supported.

### Proxy URL Formats

```bash
# HTTP proxy
HTTP_PROXY=http://proxy.example.com:8080

# HTTPS proxy (note: proxy URL is usually http://, not https://)
HTTPS_PROXY=http://proxy.example.com:8080

# Proxy with authentication
HTTP_PROXY=http://username:password@proxy.example.com:8080
```

### Common Use Cases

**Corporate network with proxy:**

```bash
# In .env
HTTP_PROXY=http://corporate-proxy.internal:3128
HTTPS_PROXY=http://corporate-proxy.internal:3128
NO_PROXY=localhost,127.0.0.1,.internal.com
```

```python
# All providers automatically use the proxy
model = AIFactory.create_language("openai", "gpt-4")
embedder = AIFactory.create_embedding("openai", "text-embedding-3-small")
```

**Bypass proxy for local services:**

```bash
# In .env
HTTP_PROXY=http://proxy.example.com:8080
HTTPS_PROXY=http://proxy.example.com:8080
NO_PROXY=localhost,127.0.0.1,ollama.local
```

```python
# External APIs go through proxy
model = AIFactory.create_language("openai", "gpt-4")

# Local Ollama bypasses proxy (if in NO_PROXY)
local_model = AIFactory.create_language("ollama", "llama3")
```

### Proxy Configuration Applies To

All provider types that use HTTP clients:
- Language Models (LLM)
- Embedding Models
- Speech-to-Text (STT)
- Text-to-Speech (TTS)
- Rerankers

## Common Parameters

### Language Models (LLM)

```python
model = AIFactory.create_language(
    provider="openai",
    model_name="gpt-4",
    config={
        # Sampling parameters
        "temperature": 0.7,      # 0.0-2.0, creativity
        "top_p": 0.9,           # Nucleus sampling
        "max_tokens": 1000,     # Response length limit

        # Output format
        "streaming": False,      # Enable token-by-token streaming
        "structured": {"type": "json"},  # JSON output mode

        # Performance
        "timeout": 60.0,        # Request timeout in seconds

        # Authentication (if not using env vars)
        "api_key": "...",

        # Provider-specific
        "organization": "...",  # OpenAI only
        "base_url": "...",      # Custom endpoints
    }
)
```

### Embeddings

```python
embedder = AIFactory.create_embedding(
    provider="openai",
    model_name="text-embedding-3-small",
    config={
        # Performance
        "timeout": 60.0,
        "embed_batch_size": 32, # Texts per request (clamped to the provider max)

        # Advanced (provider-specific)
        "task_type": EmbeddingTaskType.RETRIEVAL_QUERY,  # Jina, Google, Vertex, Voyage, Cohere, Transformers
        "late_chunking": True,  # Jina, Transformers (others warn)
        "truncate_at_max_length": True,  # Jina, Transformers (others warn)
        "output_dimensions": 512,  # All providers (the model must support it)

        # Authentication
        "api_key": "...",
    }
)
```

### Reranking

```python
reranker = AIFactory.create_reranker(
    provider="jina",
    model_name="jina-reranker-v2-base-multilingual",
    config={
        "normalize_scores": False,
        "timeout": 60.0,
        "api_key": "...",
    }
)
```

### Speech-to-Text

```python
transcriber = AIFactory.create_speech_to_text(
    provider="openai",
    model_name="whisper-1",
    config={
        "timeout": 300.0,       # Longer for audio processing
        "api_key": "...",
    }
)
```

### Text-to-Speech

```python
speaker = AIFactory.create_text_to_speech(
    provider="openai",
    model_name="tts-1",
    config={
        "timeout": 300.0,       # Longer for audio generation
        "api_key": "...",
    }
)

# Speed and audio format are arguments of the call
audio = speaker.generate_speech(
    "Hello", voice="alloy", speed=1.0, response_format="mp3"
)
```

## Configuration Patterns

### Development vs Production

**Development:**
```python
# .env.development
OPENAI_API_KEY=...
ESPERANTO_LLM_TIMEOUT=30  # Faster timeouts for testing
```

**Production:**
```python
# .env.production
OPENAI_API_KEY=...
ESPERANTO_LLM_TIMEOUT=120  # Longer timeouts for reliability
```

Load environment-specific config:

```python
import os
from dotenv import load_dotenv

env = os.getenv("ENV", "development")
load_dotenv(f".env.{env}")
```

### Multi-Environment Setup

```python
import os

def get_model():
    """Get model based on environment."""
    if os.getenv("ENV") == "production":
        # Production: OpenAI for quality
        return AIFactory.create_language("openai", "gpt-4")
    else:
        # Development: Ollama for cost savings
        return AIFactory.create_language("ollama", "llama3.2")

model = get_model()
```

### Provider Fallback

```python
def create_llm_with_fallback():
    """Try primary provider, fall back to secondary."""
    try:
        return AIFactory.create_language("openai", "gpt-4", config={"timeout": 30.0})
    except Exception as e:
        print(f"Primary failed: {e}, falling back to Groq")
        return AIFactory.create_language("groq", "openai/gpt-oss-120b")

model = create_llm_with_fallback()
```

### Multi-Provider Configuration

```python
# .env
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
JINA_API_KEY=...
ELEVENLABS_API_KEY=...

# Use best provider for each task
llm = AIFactory.create_language("anthropic", "claude-sonnet-5")
embedder = AIFactory.create_embedding("jina", "jina-embeddings-v3")
speaker = AIFactory.create_text_to_speech("elevenlabs", "eleven_multilingual_v2")
```

## Best Practices

### Security

**DO:**
- ✅ Use environment variables for API keys
- ✅ Use `.env` file in development (add to `.gitignore`)
- ✅ Use secret management in production (AWS Secrets Manager, etc.)
- ✅ Rotate API keys regularly
- ✅ Use least-privilege keys when possible

**DON'T:**
- ❌ Hard-code API keys in source code
- ❌ Commit `.env` files to version control
- ❌ Share API keys in logs or error messages
- ❌ Use production keys in development

### Performance

- **Timeouts:** Set appropriate timeouts based on expected operation duration
- **Batch Size:** Increase for embeddings when processing many texts
- **Async:** Use async methods for concurrent requests
- **Caching:** Cache model instances when possible (AIFactory does this automatically)

### Error Handling

```python
from esperanto.factory import AIFactory

try:
    model = AIFactory.create_language("openai", "gpt-4")
    response = model.chat_complete(messages)
except ValueError as e:
    # Configuration errors (invalid parameters, missing API key)
    print(f"Configuration error: {e}")
except TimeoutError as e:
    # Request timeout
    print(f"Request timed out: {e}")
except Exception as e:
    # Other errors (network, API errors, etc.)
    print(f"Error: {e}")
```

#### HTTP status of an API error

When a provider answers with a 4xx or 5xx, the call raises a `RuntimeError` with
the status in `status_code`. It is the same for language, embedding, reranking,
speech-to-text and text-to-speech models, sync and async, and for model
discovery. Use it to decide whether to try again:

```python
try:
    response = model.chat_complete(messages)
except Exception as error:
    status = getattr(error, "status_code", None)
    if status == 429 or (status is not None and status >= 500):
        print("Rate limit or server error: try again later")
    elif status is not None:
        print(f"The provider refused the request ({status}): {error}")
    else:
        raise  # no HTTP error status
```

Always read it with `getattr(error, "status_code", None)`: an error without a 4xx
or 5xx answer has no `status_code` attribute. Examples are a timeout, a failed
connection, and a failure the provider reports after it answered 200, such as an
error in the middle of a stream. [OpenAI's Realtime speech models](./providers/openai.md#realtime-models)
report most failures that way, including a wrong API key.

### Testing

**Use different providers for test vs production:**

```python
# conftest.py
import pytest
import os

@pytest.fixture
def llm():
    if os.getenv("CI"):
        # CI: Use mock or free provider
        return MockLLM()
    else:
        # Local: Use real provider
        return AIFactory.create_language("openai", "gpt-4")
```

## Validation

Esperanto validates configuration parameters:

- **Timeout:** Must be greater than 0 and at most 3600 seconds
- **Temperature:** Must be 0.0-2.0 (LLM). Claude 4.x and older take 0.0-1.0; a value outside that range is adjusted with a warning
- **API Keys:** Must be provided (via env var or config)
- **Model Names:** Validated against available models (where possible)

Invalid configuration raises `ValueError` with descriptive message.

## Complete .env Example

See `.env.example` in project root for the complete, up-to-date reference with all providers and options.

```bash
# Copy to get started
cp .env.example .env
```

## See Also

- **[Provider Comparison](./providers/README.md)** - Choose your providers
- **[Provider Setup Guides](./providers/)** - Detailed setup per provider
- **[Timeout Configuration](./advanced/timeout-configuration.md)** - Advanced timeout options
- **[Quick Start Guide](./quickstart.md)** - Get started quickly

---

**Need help with a specific provider?** → Check [Provider Setup Guides](./providers/)
