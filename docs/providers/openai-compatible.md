# OpenAI-Compatible

## Overview

The OpenAI-Compatible provider enables you to use any service that implements the OpenAI API format. This includes local deployments, custom endpoints, and third-party services, giving you maximum flexibility while maintaining Esperanto's unified interface.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ✅ | Any OpenAI-compatible chat completions endpoint |
| Embeddings | ✅ | Any OpenAI-compatible embeddings endpoint |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | Any OpenAI-compatible transcription endpoint |
| Text-to-Speech | ✅ | Any OpenAI-compatible TTS endpoint |

**Official Documentation:** Varies by implementation

## Prerequisites

### Supported Endpoints

**Local Deployments:**
- [LM Studio](https://lmstudio.ai/) - User-friendly local model server with GUI
- [Ollama](https://ollama.ai/) - Simple local model deployment (via OpenAI-compatible mode)
- [vLLM](https://docs.vllm.ai/) - High-performance inference server (see the [vLLM guide](./vllm.md))
- [LocalAI](https://localai.io/) - Self-hosted OpenAI alternative
- [text-generation-webui](https://github.com/oobabooga/text-generation-webui) - Popular WebUI for local LLMs

**Speech Services:**
- [Speaches](https://github.com/speaches-ai/speaches/) - OpenAI-compatible server for faster-whisper (STT) and Piper/Kokoro (TTS)
- [Shabdabhav](https://github.com/Hardik94/shabdabhav) - OpenAI-compatible server for Piper and Parler TTS models

**Cloud Services:**
- Custom OpenAI-format APIs
- Self-hosted embedding services
- Edge computing deployments

### Installation Requirements

Requirements vary by endpoint. For LM Studio:
1. Download from https://lmstudio.ai
2. Load a model (LLM or embedding)
3. Start the local server (default: `http://localhost:1234`)

## Environment Variables

```bash
# Generic (works for all OpenAI-compatible providers)
OPENAI_COMPATIBLE_BASE_URL="http://localhost:1234/v1"
OPENAI_COMPATIBLE_API_KEY="your-api-key"  # Optional for local endpoints

# Provider-specific (takes precedence, new in v2.7.0)
# Use these when you want different endpoints for different AI capabilities
OPENAI_COMPATIBLE_BASE_URL_LLM="http://localhost:1234/v1"
OPENAI_COMPATIBLE_API_KEY_LLM="your-key"

OPENAI_COMPATIBLE_BASE_URL_EMBEDDING="http://localhost:8080/v1"
OPENAI_COMPATIBLE_API_KEY_EMBEDDING="your-key"

OPENAI_COMPATIBLE_BASE_URL_STT="http://localhost:9000/v1"
OPENAI_COMPATIBLE_API_KEY_STT="your-key"

OPENAI_COMPATIBLE_BASE_URL_TTS="http://localhost:7000/v1"
OPENAI_COMPATIBLE_API_KEY_TTS="your-key"
```

**Configuration Precedence** (highest to lowest):
1. Direct parameters in config dictionary (`base_url=`, `api_key=`)
2. Provider-specific environment variables (`OPENAI_COMPATIBLE_BASE_URL_LLM`, etc.)
3. Generic environment variables (`OPENAI_COMPATIBLE_BASE_URL`, etc.)
4. Default values

This allows you to use different OpenAI-compatible endpoints for different AI capabilities (LLM, Embedding, STT, TTS) without code changes.

## Custom Provider Profiles

If you frequently use an OpenAI-compatible endpoint, you can register it as a named provider profile instead of specifying `base_url` every time:

```python
from esperanto import AIFactory, OpenAICompatibleProfile

# Register your endpoint once
AIFactory.register_openai_compatible_profile(
    OpenAICompatibleProfile(
        name="my-company",
        base_url="https://llm.internal.company.com/v1",
        api_key_env="MY_COMPANY_LLM_KEY",
        default_models={"language": "llama-3-70b"},
    )
)

# Then use it like any built-in provider
model = AIFactory.create_language("my-company", "llama-3-70b")
response = model.chat_complete(messages)
```

These OpenAI-compatible providers are already registered as built-in profiles. Pass the name to the factory, for example `AIFactory.create_language("novita", "moonshotai/kimi-k2.5")` with `NOVITA_API_KEY`:

- [DashScope (Qwen)](./dashscope.md): `dashscope`
- [DeepSeek](./deepseek.md): `deepseek`
- [Eden AI](./edenai.md): `edenai`
- [MiniMax](./minimax.md): `minimax`
- [Novita](./novita.md): `novita`
- [oMLX](./omlx.md): `omlx`
- [PayPerQ (PPQ)](./ppq.md): `ppq`
- [SiliconFlow](./siliconflow.md): `siliconflow`
- [xAI](./xai.md): `xai`
- [Z.ai](./zai.md): `zai`

### Multi-Modality Profiles

A profile serves **language only** by default. If your endpoint also exposes
OpenAI-compatible embedding, speech-to-text, or text-to-speech, declare those
modalities via `capabilities` and give each a default model in `default_models`:

```python
AIFactory.register_openai_compatible_profile(
    OpenAICompatibleProfile(
        name="my-gateway",
        base_url="https://gateway.internal.company.com/v1",
        api_key_env="MY_GATEWAY_KEY",
        capabilities={"language", "embedding"},
        default_models={
            "language": "llama-3-70b",
            "embedding": "bge-large-en",
        },
    )
)

llm = AIFactory.create_language("my-gateway", "llama-3-70b")
emb = AIFactory.create_embedding("my-gateway", "bge-large-en")
```

Notes:

- **Opt-in.** Requesting a modality a profile doesn't declare raises
  `ProviderCapabilityError` (e.g. `create_embedding("deepseek", ...)` — DeepSeek
  is language-only). This keeps the provider matrix honest.
- **Embedding batch ceiling.** Set `max_embed_batch_size` to a positive
  integer in `OpenAICompatibleProfile(...)` if the endpoint accepts fewer
  than 2048 texts per request. The model's `embed_batch_size` option can
  lower the profile's ceiling but cannot raise it.
- **Token usage in LangChain streams.** Set `supports_stream_usage=True` if the
  endpoint accepts `stream_options: {"include_usage": true}`. Streams from
  `to_langchain()` then include `usage_metadata`. It is off by default because
  some endpoints reject the option, and it does not apply when the profile's
  base URL is overridden to another host or port.
- **Model listing.** `AIFactory.get_provider_models("my-gateway")` works for any
  registered profile. See
  [Model Discovery](../advanced/model-discovery.md#provider-profiles).
- **Hybrid providers.** If a first-class class already exists for a name+modality
  (e.g. xAI has a first-class TTS class), a language-only profile of the same
  name leaves that class untouched — `create_text_to_speech("xai", ...)` still
  uses the first-class implementation.
- **No default → error, not a placeholder.** A profile that declares a modality
  but sets no default in `default_models` requires the caller to pass a
  `model_name`; otherwise a clear error is raised rather than a generic
  placeholder the endpoint may not serve.
- **Deprecation.** `default_model="..."` is deprecated in favor of
  `default_models={"language": "..."}`; it still works as a language alias and
  emits a `DeprecationWarning`.
- **No-auth / local endpoints.** For a local server that needs no API key (e.g.
  [oMLX](./omlx.md)), set `requires_api_key=False`; a
  missing key then falls back to `"not-required"` instead of raising. The
  built-in **oMLX** profile (`omlx`, `capabilities={"language", "embedding"}`,
  base URL `http://localhost:11435/v1`, override via `OMLX_API_BASE`) uses this.
  It sets no default models, so pass a `model_name` for whatever MLX model you
  have loaded.

## Quick Start

### Via Factory (Recommended)

```python
from esperanto.factory import AIFactory

# Language model
model = AIFactory.create_language(
    "openai-compatible",
    "your-model-name",
    config={"base_url": "http://localhost:1234/v1"}
)

# Embedding model
embedder = AIFactory.create_embedding(
    "openai-compatible",
    "nomic-embed-text",
    config={"base_url": "http://localhost:1234/v1"}
)

# Speech-to-text
transcriber = AIFactory.create_speech_to_text(
    "openai-compatible",
    "faster-whisper-large-v3",
    config={"base_url": "http://localhost:8000"}
)

# Text-to-speech
speaker = AIFactory.create_text_to_speech(
    "openai-compatible",
    "piper-tts",
    config={"base_url": "http://localhost:8000"}
)
```

### Direct Instantiation

```python
from esperanto.providers.llm.openai_compatible import OpenAICompatibleLanguageModel
from esperanto.providers.embedding.openai_compatible import OpenAICompatibleEmbeddingModel
from esperanto.providers.stt.openai_compatible import OpenAICompatibleSpeechToTextModel
from esperanto.providers.tts.openai_compatible import OpenAICompatibleTextToSpeechModel

# Language model
llm = OpenAICompatibleLanguageModel(
    base_url="http://localhost:1234/v1",
    api_key="not-required",  # Often not needed
    model_name="your-model-name"
)

# Embedding model
embedder = OpenAICompatibleEmbeddingModel(
    base_url="http://localhost:1234/v1",
    model_name="nomic-embed-text"
)

# Speech-to-text
stt = OpenAICompatibleSpeechToTextModel(
    base_url="http://localhost:8000",
    model_name="faster-whisper-large-v3"
)

# Text-to-speech
tts = OpenAICompatibleTextToSpeechModel(
    base_url="http://localhost:8000",
    model_name="piper-tts"
)
```

## Capabilities

### Language Models (LLM)

**Common Endpoints:**
- LM Studio: `http://localhost:1234/v1`
- Ollama: `http://localhost:11434/v1`
- vLLM: `http://localhost:8000/v1`
- Custom: `https://your-endpoint.com/v1`

**Configuration:**

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language(
    "openai-compatible",
    "lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF",
    config={
        "base_url": "http://localhost:1234/v1",  # Required
        "api_key": "lm-studio",                   # Optional
        "temperature": 0.7,                       # Standard OpenAI params
        "max_tokens": 1000,
        "streaming": True
    }
)
```

Model names that start with `o1`, `o3`, `o4` or `gpt-5`, and the GPT-6 family, are
handled as reasoning models: a `temperature` or `top_p` other than Esperanto's
default is dropped with a `UserWarning` that names it (see the
[OpenAI guide](openai.md)).

**Example - LM Studio:**

```python
from esperanto.factory import AIFactory

# Connect to LM Studio running locally
model = AIFactory.create_language(
    "openai-compatible",
    "lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF",
    config={
        "base_url": "http://localhost:1234/v1",
        "api_key": "lm-studio"
    }
)

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain quantum computing in simple terms."}
]

# Regular completion
response = model.chat_complete(messages)
print(response.choices[0].message.content)

# Streaming completion
for chunk in model.chat_complete(messages, stream=True):
    print(chunk.choices[0].delta.content, end="", flush=True)
```

**Example - vLLM:**

```python
# Connect to vLLM server
model = AIFactory.create_language(
    "openai-compatible",
    "facebook/opt-125m",
    config={
        "base_url": "http://localhost:8000/v1",
        "temperature": 0.8
    }
)

response = model.chat_complete(messages)
```

**Example - Custom Endpoint:**

```python
# Use any OpenAI-compatible endpoint
model = AIFactory.create_language(
    "openai-compatible",
    "custom-model",
    config={
        "base_url": "https://api.yourcompany.com/v1",
        "api_key": "your-service-token"
    }
)

response = model.chat_complete(messages)
```

**Example - JSON Mode:**

```python
# Note: JSON mode support depends on endpoint implementation
model = AIFactory.create_language(
    "openai-compatible",
    "your-model",
    config={
        "base_url": "http://localhost:1234/v1",
        "structured": {"type": "json"}
    }
)

messages = [{
    "role": "user",
    "content": "List three programming languages as JSON"
}]

response = model.chat_complete(messages)
```

### Embeddings

**Common Models (via LM Studio/LocalAI):**
- nomic-embed-text (768 dimensions)
- all-MiniLM-L6-v2 (384 dimensions)
- e5-large-v2 (1024 dimensions)
- bge-large-en-v1.5 (1024 dimensions)

**Configuration:**

```python
from esperanto.factory import AIFactory

embedder = AIFactory.create_embedding(
    "openai-compatible",
    "nomic-embed-text",
    config={
        "base_url": "http://localhost:1234/v1",
        "api_key": "not-required",              # Often not needed
        "timeout": 120,                          # Default: 120 seconds
        "output_dimensions": 512                 # Optional, sent as `dimensions` if set
    }
)
```

**Example - Basic Embeddings:**

```python
from esperanto.factory import AIFactory

# Create embedding model
embedder = AIFactory.create_embedding(
    "openai-compatible",
    "nomic-embed-text",
    config={"base_url": "http://localhost:1234/v1"}
)

# Generate embeddings
texts = ["Hello, world!", "Local embeddings are great"]
response = embedder.embed(texts)

# Access embeddings
for i, vector in enumerate(response):
    print(f"Text {i}: {len(vector)} dimensions")
```

**Example - Large Batch Processing:**

```python
# Increase timeout for large batches
embedder = AIFactory.create_embedding(
    "openai-compatible",
    "nomic-embed-text",
    config={
        "base_url": "http://localhost:1234/v1",
        "timeout": 300  # 5 minutes for large batches
    }
)

# Process many documents
large_batch = [f"Document {i}" for i in range(1000)]
response = embedder.embed(large_batch)
```

Set `output_dimensions` only if your endpoint and model accept `dimensions`.

`task_type` has no effect with this provider, but an unknown value still raises `ValueError`. See [Task-Aware Embeddings](../advanced/task-aware-embeddings.md) for providers that support it.

### Speech-to-Text

**Supported Implementations:**
- [Speaches](https://github.com/speaches-ai/speaches/) - faster-whisper models
- Custom faster-whisper deployments
- OpenAI Whisper servers
- Custom STT endpoints

**Configuration:**

```python
from esperanto.factory import AIFactory

transcriber = AIFactory.create_speech_to_text(
    "openai-compatible",
    "faster-whisper-large-v3",
    config={
        "base_url": "http://localhost:8000",
        "api_key": "your-api-key",  # Optional
        "timeout": 600               # 10 minutes for large files
    }
)
```

**Example - Basic Transcription:**

```python
from esperanto.factory import AIFactory

# Create STT model
stt = AIFactory.create_speech_to_text(
    "openai-compatible",
    "faster-whisper-large-v3",
    config={"base_url": "http://localhost:8000"}
)

# Transcribe audio
response = stt.transcribe("meeting.mp3")
print(response.text)
```

**Example - With Language and Context:**

```python
# Improve accuracy with language and context
response = stt.transcribe(
    "podcast.wav",
    language="en",
    prompt="This is a technical discussion about AI and machine learning"
)
print(f"Transcription: {response.text}")
print(f"Language: {response.language}")
```

**Segments and Duration:**

When the model name contains "whisper", Esperanto requests `verbose_json`, so
`response.segments` and `response.duration` are filled if the server returns
them. `response.language` is then the one the server reports, such as `english`.
Other model names get `json`. If your server rejects `verbose_json`, set
`response_format` to `json` in `config`. If your Whisper model has a different name,
ask for `verbose_json` yourself:

```python
stt = AIFactory.create_speech_to_text(
    "openai-compatible",
    "my-finetune",
    config={
        "base_url": "http://localhost:8000",
        "response_format": "verbose_json"
    }
)
response = stt.transcribe("meeting.mp3")
for segment in response.segments or []:
    print(f"[{segment.start:.2f}s - {segment.end:.2f}s] {segment.text}")
```

**Example - Async Transcription:**

```python
async def transcribe_batch():
    stt = AIFactory.create_speech_to_text(
        "openai-compatible",
        "faster-whisper-large-v3",
        config={"base_url": "http://localhost:8000"}
    )

    files = ["audio1.mp3", "audio2.wav", "audio3.m4a"]
    for audio_file in files:
        response = await stt.atranscribe(audio_file)
        print(f"{audio_file}: {response.text[:100]}...")

# Run async
# await transcribe_batch()
```

### Text-to-Speech

**Supported Implementations:**
- [Speaches](https://github.com/speaches-ai/speaches/) - Piper, Kokoro models
- [Shabdabhav](https://github.com/Hardik94/shabdabhav) - Piper and Parler models
- Custom Piper-TTS deployments
- Custom TTS endpoints

**Configuration:**

```python
from esperanto.factory import AIFactory

speaker = AIFactory.create_text_to_speech(
    "openai-compatible",
    "piper-tts",
    config={
        "base_url": "http://localhost:8000",  # Required
        "api_key": "your-api-key"             # Optional
    }
)
```

**Example - Basic TTS:**

```python
from esperanto.factory import AIFactory

# Create TTS model
tts = AIFactory.create_text_to_speech(
    "openai-compatible",
    "speaches-ai/Kokoro-82M-v1.0-ONNX",
    config={"base_url": "http://localhost:8000"}
)

# Generate speech
response = tts.generate_speech(
    text="Hello from OpenAI-compatible TTS!",
    voice="af_heart",  # Use voice supported by your endpoint
    output_file="output.mp3"
)

print(f"Generated {len(response.audio_data)} bytes of audio")
```

**Example - Async TTS:**

```python
async def generate_speech_async():
    tts = AIFactory.create_text_to_speech(
        "openai-compatible",
        "piper-tts",
        config={"base_url": "http://localhost:8000"}
    )

    response = await tts.agenerate_speech(
        text="Async speech generation example",
        voice="en_US-amy-medium"
    )
    return response.audio_data

# Run async
# audio = await generate_speech_async()
```

**Example - Custom Parameters:**

```python
# Pass additional parameters supported by your endpoint
response = tts.generate_speech(
    text="Custom speech generation",
    voice="en_US-amy-medium",
    speed=1.2,              # Custom parameter
    response_format="wav",  # Audio format: mp3, opus, aac, flac, wav, pcm
    quality="high"          # Custom parameter
)
```

## Advanced Features

### Sending Provider-Specific Extras

Some OpenAI-compatible servers (vLLM, llama.cpp, text-generation-webui, etc.) accept request body fields that are not part of the OpenAI spec, such as `top_k`, `min_p`, `repetition_penalty`, or `guided_json` for structured generation. You can pass these via `extra_body`.

**Instance-level extras** — applied to every request made by this model instance:

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language(
    "openai-compatible",
    "meta-llama/Llama-3-70b",
    config={
        "base_url": "http://localhost:8000/v1",
        "extra_body": {"top_k": 40, "repetition_penalty": 1.1},
    },
)

response = model.chat_complete(messages)  # top_k and repetition_penalty included
```

**Per-call extras** — applied only to that specific call, passed as a keyword argument:

```python
# Use guided_json for structured output via vLLM
schema = {"type": "object", "properties": {"name": {"type": "string"}}}
response = model.chat_complete(messages, extra_body={"guided_json": schema})
```

**Merge semantics** — when both instance-level and per-call extras are provided, they are shallow-merged with the per-call value winning on key collision:

```python
model = AIFactory.create_language(
    "openai-compatible",
    "my-model",
    config={
        "base_url": "http://localhost:8000/v1",
        "extra_body": {"top_k": 40},  # default for all calls
    },
)

# This call uses top_k=99 (per-call overrides) and guided_json from per-call
response = model.chat_complete(
    messages,
    extra_body={"top_k": 99, "guided_json": schema},
)
```

Passing `extra_body=None` or `extra_body={}` at call time leaves the instance-level extras unchanged.

**Reserved keys** — a small set of keys is stripped from `extra_body` before merging into the payload, because Esperanto already manages them via dedicated arguments and allowing an override would desync the request from the response-handling logic:

- `stream` — controlled by the `stream=` argument; the response-parsing branch is selected from that, so flipping the wire value via `extra_body` would mismatch parsing.
- `tools`, `tool_choice`, `parallel_tool_calls` — controlled by the `tools=` / `tool_choice=` / `parallel_tool_calls=` arguments; the tool-call validator (`validate_tool_calls=True`) checks responses against the resolved tool set, so overriding via `extra_body` would validate against the wrong schema.

If you pass any of these inside `extra_body`, they are dropped with a debug log. Use the dedicated arguments instead.

**LangChain** — `to_langchain()` forwards the instance-level `extra_body` to `ChatOpenAI(extra_body=...)`, with the same reserved keys stripped. Per-call extras only apply to `chat_complete` / `achat_complete`.

### Multi-Endpoint Configuration

Use different endpoints for different capabilities:

```bash
# Set up environment for multiple endpoints
export OPENAI_COMPATIBLE_BASE_URL_LLM="http://localhost:1234/v1"
export OPENAI_COMPATIBLE_BASE_URL_EMBEDDING="http://localhost:8080/v1"
export OPENAI_COMPATIBLE_BASE_URL_STT="http://192.168.1.100:9000"
export OPENAI_COMPATIBLE_BASE_URL_TTS="http://192.168.1.100:7000"
```

```python
# Each capability automatically uses its specific endpoint
llm = AIFactory.create_language("openai-compatible", "llama-3")
embedder = AIFactory.create_embedding("openai-compatible", "nomic-embed")
stt = AIFactory.create_speech_to_text("openai-compatible", "whisper")
tts = AIFactory.create_text_to_speech("openai-compatible", "piper")
```

### Model Discovery

Some endpoints support listing available models:

```python
# If endpoint supports /v1/models
model = AIFactory.create_language(
    "openai-compatible",
    "any-model",
    config={"base_url": "http://localhost:1234/v1"}
)

# The provider will query available models automatically
```

### Graceful Degradation

The provider handles varying feature support:

```python
try:
    # Attempt JSON mode
    model = AIFactory.create_language(
        "openai-compatible",
        "model-name",
        config={
            "base_url": "http://localhost:1234/v1",
            "structured": {"type": "json"}
        }
    )
    response = model.chat_complete(messages)
except Exception as e:
    # Falls back gracefully if not supported
    print(f"JSON mode not supported: {e}")
```

### LangChain Integration

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language(
    "openai-compatible",
    "your-model",
    config={"base_url": "http://localhost:1234/v1"}
)

langchain_model = model.to_langchain()

# Use with LangChain
response = langchain_model.invoke("Hello!")
print(response.content)
```

## Troubleshooting

### Common Errors

**Connection Error:**
```
Error: Failed to connect to endpoint
```
**Solution:**
1. Ensure your endpoint is running and accessible
2. Verify the base URL is correct (include `/v1` if required)
3. Check firewall/network settings

**Authentication Error:**
```
Error: Unauthorized
```
**Solution:**
1. Check if your endpoint requires an API key
2. Verify the API key is correct
3. Some local endpoints don't require authentication - try removing the api_key

**Model Not Found:**
```
Error: Model 'xxx' not found
```
**Solution:**
1. Verify your model name matches what's loaded in your endpoint
2. Check the endpoint's model list (if available)
3. For LM Studio: ensure the model is loaded in the GUI

**Timeout Error:**
```
Error: Request timed out
```
**Solution:** Increase timeout for large requests:
```python
config={
    "base_url": "http://localhost:1234/v1",
    "timeout": 600  # 10 minutes
}
```

### LM Studio Setup

1. Download and install [LM Studio](https://lmstudio.ai/)
2. Download a model from the "Discover" tab
3. Load the model in the "Chat" tab
4. Click the "Local Server" tab and start the server
5. Use base URL: `http://localhost:1234/v1`

**LM Studio Example:**
```python
model = AIFactory.create_language(
    "openai-compatible",
    "lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF",
    config={
        "base_url": "http://localhost:1234/v1",
        "api_key": "not-required"
    }
)
```

### Endpoint Compatibility

**Required Endpoints:**
- **LLM**: `POST /v1/chat/completions`
- **Embedding**: `POST /v1/embeddings`
- **STT**: `POST /audio/transcriptions`
- **TTS**: `POST /audio/speech`

**Optional Endpoints:**
- `GET /v1/models` - List available models
- `GET /audio/voices` - List available voices (TTS)

## Use Cases

### When to Choose OpenAI-Compatible

**Perfect for:**
- Privacy-sensitive applications (local processing)
- Local/on-premise deployments
- Custom or specialized models
- Cost optimization with high volume
- Development and testing environments
- Air-gapped/offline environments
- Integration with existing local infrastructure

**Consider alternatives if:**
- Want zero-setup cloud solution
- Need guaranteed enterprise SLA
- Prefer not to manage infrastructure
- Want cutting-edge cloud features immediately

### Deployment Scenarios

**1. Local Development:**
```python
# LM Studio for easy local testing
model = AIFactory.create_language(
    "openai-compatible",
    "local-model",
    config={"base_url": "http://localhost:1234/v1"}
)
```

**2. Production Self-Hosted:**
```python
# vLLM for high-performance production
model = AIFactory.create_language(
    "openai-compatible",
    "production-model",
    config={
        "base_url": "https://llm.yourcompany.com/v1",
        "api_key": "your-service-token"
    }
)
```

**3. Edge Computing:**
```python
# Local inference on edge devices
model = AIFactory.create_language(
    "openai-compatible",
    "edge-model",
    config={"base_url": "http://edge-device.local:8000/v1"}
)
```

## See Also

- [Language Models Guide](../capabilities/llm.md)
- [Embeddings Guide](../capabilities/embedding.md)
- [Speech-to-Text Guide](../capabilities/speech-to-text.md)
- [Text-to-Speech Guide](../capabilities/text-to-speech.md)
- [Ollama Provider](./ollama.md)
- [OpenAI Provider](./openai.md)
