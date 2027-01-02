# Provider Guide

Welcome to the Esperanto provider guide. This page helps you choose the right AI provider for your needs.

## Provider Support Matrix

| Provider | LLM | Embedding | Reranking | Speech-to-Text | Text-to-Speech | JSON Mode |
|----------|-----|-----------|-----------|----------------|----------------|-----------|
| [OpenAI](./openai.md) | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [OpenAI-Compatible](./openai-compatible.md) | ✅ | ✅ | ❌ | ✅ | ✅ | ⚠️* |
| [Anthropic](./anthropic.md) | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| [Google (GenAI)](./google.md) | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [Vertex AI](./vertex.md) | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ |
| [Azure OpenAI](./azure.md) | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [Groq](./groq.md) | ✅ | ❌ | ❌ | ✅ | ❌ | ✅ |
| [Ollama](./ollama.md) | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| [Mistral](./mistral.md) | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [DeepSeek](./deepseek.md) | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| [SiliconFlow](./siliconflow.md) | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| [Perplexity](./perplexity.md) | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| [xAI](./xai.md) | ✅ | ❌ | ❌ | ❌ | ✅ | ❌ |
| [DashScope (Qwen)](./dashscope.md) | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| [MiniMax](./minimax.md) | ✅ | ❌ | ❌ | ❌ | ✅ | ✅ |
| [Novita](./novita.md)* | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| [Z.ai](./zai.md) | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| [oMLX](./omlx.md)* | ✅ | ✅ | ❌ | ❌ | ❌ | ⚠️* |
| [OpenRouter](./openrouter.md) | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [PayPerQ (PPQ)](./ppq.md) | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| [Lokutor](./lokutor.md)* | ❌ | ❌ | ❌ | ✅ | ✅ | ❌ |
| [Eden AI](./edenai.md) | ✅ | ✅ | ❌ | ❌ | ❌ | ✅ |
| [Transformers](./transformers.md) | ❌ | ✅ | ✅ | ❌ | ❌ | ❌ |
| [Jina](./jina.md) | ❌ | ✅ | ✅ | ❌ | ❌ | ❌ |
| [Voyage](./voyage.md) | ❌ | ✅ | ✅ | ❌ | ❌ | ❌ |
| [Cohere](./cohere.md) | ✅ | ✅ | ✅ | ❌ | ❌ | ✅ |
| [ElevenLabs](./elevenlabs.md) | ❌ | ❌ | ❌ | ✅ | ✅ | ❌ |
| [Deepgram](./deepgram.md) | ❌ | ❌ | ❌ | ✅ | ✅ | ❌ |

*⚠️ OpenAI-Compatible: JSON mode support depends on the specific endpoint implementation

*Novita is available as a built-in OpenAI-compatible LLM profile. Use `AIFactory.create_language("novita", "moonshotai/kimi-k2.5")` with `NOVITA_API_KEY`. See [Novita](./novita.md).

*oMLX is a built-in OpenAI-compatible profile for the local oMLX MLX server (language + embedding, no API key). Use `AIFactory.create_language("omlx", "<your-model>")`; base URL defaults to `http://localhost:11435/v1` (override via `OMLX_API_BASE`). See [oMLX](./omlx.md).

*Lokutor is a built-in OpenAI-compatible profile for [Lokutor](https://lokutor.com) speech-to-text and text-to-speech (default models `whisper-1` and `tts-1`). Use `AIFactory.create_speech_to_text("lokutor", "whisper-1")` and `AIFactory.create_text_to_speech("lokutor", "tts-1")` with `LOKUTOR_API_KEY`. See [Lokutor](./lokutor.md).

## Quick Selection Guide

### By Use Case

#### Need Multi-Modal Capabilities?

**All-in-One Providers:**
- **[OpenAI](./openai.md)**: LLM (including GPT-6 family) + Embedding + STT + TTS (industry standard)
- **[Azure OpenAI](./azure.md)**: Same as OpenAI + enterprise compliance
- **[Google GenAI](./google.md)**: LLM + Embedding + STT + TTS (competitive pricing)
- **[PayPerQ (PPQ)](./ppq.md)**: LLM + Embedding + STT + TTS (pay-as-you-go gateway, single key)
- **[OpenAI-Compatible](./openai-compatible.md)**: Use different endpoints for different capabilities

**Partial Multi-Modal:**
- **[Groq](./groq.md)**: LLM + STT (fastest inference)
- **[Vertex AI](./vertex.md)**: LLM + Embedding + TTS (Google Cloud)
- **[ElevenLabs](./elevenlabs.md)**: STT + TTS (premium voice quality)
- **[Lokutor](./lokutor.md)**: STT + TTS (OpenAI-compatible profile, multilingual)
#### Need Privacy/Local Deployment?

**Fully Local:**
- **[Ollama](./ollama.md)**: LLM + Embedding (simple setup, no API costs)
- **[Transformers](./transformers.md)**: Embedding + Reranking (100+ models, offline)
- **[oMLX](./omlx.md)**: LLM + Embedding on Apple Silicon (MLX, no API key)
- **[OpenAI-Compatible](./openai-compatible.md)**: Connect to local LM Studio, vLLM, or Ollama

**Self-Hosted Options:**
- **[Azure OpenAI](./azure.md)**: Private cloud deployment
- **[Vertex AI](./vertex.md)**: Google Cloud with VPC/security controls

#### Need Enterprise Features?

**Enterprise-Ready:**
- **[Azure OpenAI](./azure.md)**: SLA, compliance, private endpoints, regional control
- **[Vertex AI](./vertex.md)**: Google Cloud security, IAM, audit logs
- **[OpenAI](./openai.md)**: Enterprise tier available
- **[Mistral](./mistral.md)**: European data residency

#### Need Cost Optimization?

**Most Cost-Effective:**
- **[Ollama](./ollama.md)**: Free (local deployment)
- **[Transformers](./transformers.md)**: Free (local deployment)
- **[OpenAI-Compatible](./openai-compatible.md)**: Free (local deployment)
- **[DeepSeek](./deepseek.md)**: Low API costs, strong performance
- **[SiliconFlow](./siliconflow.md)**: Cost-effective access to DeepSeek, Qwen, and other models
- **[OpenRouter](./openrouter.md)**: Compare prices across providers, some free models

**Good Value:**
- **[Google GenAI](./google.md)**: Competitive pricing, generous free tier
- **[Groq](./groq.md)**: Fast + affordable

### By Capability

#### Language Models (LLM)

**Best Overall Quality:**
- **[OpenAI](./openai.md)**: GPT-4o, o1, o3, o4 (industry standard)
- **[Anthropic](./anthropic.md)**: Claude Sonnet 5.5, Opus 5.5 (excellent reasoning, 1M-token context)

**Best for Reasoning:**
- **[Anthropic](./anthropic.md)**: Claude Opus 5.5, Fable 5.2 (complex reasoning)
- **[DeepSeek](./deepseek.md)**: deepseek-reasoner (step-by-step reasoning)
- **[SiliconFlow](./siliconflow.md)**: DeepSeek and Qwen model access through one OpenAI-compatible API
- **[OpenAI](./openai.md)**: o1, o3, o4 series (advanced reasoning)

**Fastest Inference:**
- **[Groq](./groq.md)**: LPU architecture, ultra-fast responses
- **[OpenAI](./openai.md)**: GPT-4o-mini, GPT-3.5 Turbo

**Best for Code:**
- **[OpenAI](./openai.md)**: GPT-4o, o1 series
- **[Anthropic](./anthropic.md)**: Claude Sonnet 5.5, Opus 5.5
- **[DeepSeek](./deepseek.md)**: Strong coding capabilities
- **[SiliconFlow](./siliconflow.md)**: DeepSeek and Qwen coding models

**Real-Time Information:**
- **[Perplexity](./perplexity.md)**: Web search integration, citations
- **[xAI](./xai.md)**: Real-time knowledge

**Multiple Models Access:**
- **[OpenRouter](./openrouter.md)**: Hundreds of models from many providers
- **[Novita](./novita.md)**: 200+ open-source models (OpenAI-compatible profile)
- **[PayPerQ (PPQ)](./ppq.md)**: hundreds of models across LLM/embedding/STT/TTS, pay-as-you-go with one key
- **[Eden AI](./edenai.md)**: LLM + Embedding through one European gateway, with a dedicated EU endpoint

**Local Deployment:**
- **[Ollama](./ollama.md)**: Llama, Mistral, Qwen, etc.
- **[OpenAI-Compatible](./openai-compatible.md)**: LM Studio, vLLM

#### Embeddings

**Best Overall:**
- **[OpenAI](./openai.md)**: text-embedding-3-large, text-embedding-3-small (industry standard)
- **[Voyage](./voyage.md)**: voyage-3 (specialized retrieval, 32K context)

**Advanced Features:**
- **[Jina](./jina.md)**: Native task types, late chunking, dimension control, multilingual
- **[Google](./google.md)**: Native task type support, 8 task types

**Local/Privacy:**
- **[Transformers](./transformers.md)**: 100+ HuggingFace models, completely offline
- **[Ollama](./ollama.md)**: Local models with simple setup

**Domain-Specific:**
- **[Voyage](./voyage.md)**: voyage-code-2 (code), voyage-law-2 (legal), voyage-finance-2 (finance)

**Multilingual:**
- **[Jina](./jina.md)**: jina-embeddings-v3 (multilingual excellence)
- **[Google](./google.md)**: text-multilingual-embedding-002
- **[Mistral](./mistral.md)**: mistral-embed (multilingual)

**Enterprise:**
- **[Azure](./azure.md)**: text-embedding-3-large, text-embedding-3-small (private cloud)
- **[Vertex AI](./vertex.md)**: text-embedding-004 (Google Cloud)
- **[Cohere](./cohere.md)**: embed-v4.0 (input_type-aware, enterprise-grade)

#### Reranking

**All Reranking Providers:**
- **[Jina](./jina.md)**: Multilingual (100+ languages), production-ready
- **[Voyage](./voyage.md)**: rerank-2, rerank-1 (high accuracy)
- **[Cohere](./cohere.md)**: rerank-v4.0-pro, rerank-v3.5 (high accuracy)
- **[Transformers](./transformers.md)**: Universal support (any CrossEncoder model), local/offline

**Best for Multilingual:**
- **[Jina](./jina.md)**: jina-reranker-v2-base-multilingual

**Best for Privacy:**
- **[Transformers](./transformers.md)**: Completely local processing

**Best for Accuracy:**
- **[Voyage](./voyage.md)**: Specialized for retrieval tasks

#### Speech-to-Text

**Best Overall:**
- **[OpenAI](./openai.md)**: Whisper-1 (accurate, multilingual)
- **[Groq](./groq.md)**: whisper-large-v3 (fastest transcription)

**Enterprise:**
- **[Azure](./azure.md)**: whisper (private cloud, compliance)

**Premium Quality:**
- **[ElevenLabs](./elevenlabs.md)**: Advanced speech recognition

**Local Deployment:**
- **[OpenAI-Compatible](./openai-compatible.md)**: faster-whisper, local Whisper

#### Text-to-Speech

**Best Voice Quality:**
- **[ElevenLabs](./elevenlabs.md)**: Premium voices, voice cloning, emotional control

**Best Overall:**
- **[OpenAI](./openai.md)**: tts-1, tts-1-hd (natural voices, good quality)

**Most Voices:**
- **[Google](./google.md)**: 30+ unique voices with personalities

**Enterprise:**
- **[Azure](./azure.md)**: Custom neural voices, private cloud
- **[Vertex AI](./vertex.md)**: Multi-speaker support, Google Cloud

**Local Deployment:**
- **[OpenAI-Compatible](./openai-compatible.md)**: Connect to local TTS endpoints

## Feature Comparison

### LLM Features

| Provider | Streaming | JSON Mode | Long Context | Max Context |
|----------|-----------|-----------|--------------|-------------|
| [OpenAI](./openai.md) | ✅ | ✅ | ✅ | 128K-200K |
| [Anthropic](./anthropic.md) | ✅ | ✅ | ✅ | 200K-1M |
| [Google](./google.md) | ✅ | ✅ | ✅ | 1M |
| [Azure](./azure.md) | ✅ | ✅ | ✅ | 128K-200K |
| [Groq](./groq.md) | ✅ | ✅ | ✅ | Model-dependent (128K on GPT-OSS) |
| [Mistral](./mistral.md) | ✅ | ✅ | ✅ | 128K |
| [DeepSeek](./deepseek.md) | ✅ | ✅ | ✅ | 64K |
| [SiliconFlow](./siliconflow.md) | ✅ | ✅ | ✅ | Model-dependent |
| [Perplexity](./perplexity.md) | ✅ | ✅ | ✅ | 127K-200K |
| [xAI](./xai.md) | ✅ | ❌ | ✅ | 128K |
| [DashScope](./dashscope.md) | ✅ | ✅ | ✅ | 1M (qwen-max-longcontext) |
| [MiniMax](./minimax.md) | ✅ | ✅ | ✅ | 1M |
| [Novita](./novita.md) | ✅ | ✅ | ✅ | Model-dependent |
| [Z.ai](./zai.md) | ✅ | ✅ | ✅ | Model-dependent |
| [OpenRouter](./openrouter.md) | ✅ | ✅ | ✅ | Varies |
| [Ollama](./ollama.md) | ✅ | ❌ | ✅ | Model-dependent |
| [OpenAI-Compatible](./openai-compatible.md) | ✅ | ⚠️ | ⚠️ | Endpoint-dependent |

### Embedding Features

| Provider | Task Types | Late Chunking | Truncate at Max Length | Output Dimensions | Max Input |
|----------|-----------|---------------|------------------------|-------------------|-----------|
| [OpenAI](./openai.md) | ❌ | ❌ | ❌ | Some models | 8K tokens |
| [Google](./google.md) | Native (8 types) | ❌ | ❌ | Some models | 3K tokens |
| [Jina](./jina.md) | Native | Native | Native | ✅ (64-1024) | 8K tokens |
| [Voyage](./voyage.md) | Native (query, document) | ❌ | ❌ | Some models | 4K-32K tokens |
| [Cohere](./cohere.md) | Native (4 types) | ❌ | ❌ | Some models | 128K tokens |
| [Azure](./azure.md) | ❌ | ❌ | ❌ | Some models | 8K tokens |
| [Mistral](./mistral.md) | ❌ | ❌ | ❌ | Some models | 8K tokens |
| [Transformers](./transformers.md) | Emulated | Emulated | ✅ | Emulated | Model-dependent |
| [Ollama](./ollama.md) | ❌ | ❌ | ❌ | Some models | Model-dependent |
| [Vertex AI](./vertex.md) | Native (8 types) | ❌ | ❌ | Some models | 3K tokens |
| [OpenRouter](./openrouter.md) | ❌ | ❌ | ❌ | Some models | Model-dependent |
| [OpenAI-Compatible](./openai-compatible.md) | ❌ | ❌ | ❌ | Endpoint-dependent | Endpoint-dependent |

Late chunking is `late_chunking` and truncation is `truncate_at_max_length`.
Turning on either one with a provider marked ❌ emits a `UserWarning`; see
[Unsupported Options](../capabilities/embedding.md#unsupported-options).

## Getting Started

1. **Choose a provider** based on your requirements (see selection guide above)
2. **Read the provider page** for detailed setup instructions
3. **Get API credentials** (if required)
4. **Set environment variables** from `.env.example`
5. **Start coding** with the examples in each provider guide

## Environment Setup

See the root `.env.example` file for all available environment variables:

```bash
# Copy and customize
cp .env.example .env

# Edit with your API keys
nano .env
```

For detailed configuration, see [Configuration Guide](../configuration.md).

## Common Patterns

### Single Provider Setup

```python
from esperanto.factory import AIFactory

# All capabilities from one provider
llm = AIFactory.create_language("openai", "gpt-4")
embedder = AIFactory.create_embedding("openai", "text-embedding-3-small")
transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")
speaker = AIFactory.create_text_to_speech("openai", "tts-1")
```

### Multi-Provider Setup

```python
from esperanto.factory import AIFactory

# Best-in-class for each capability
llm = AIFactory.create_language("anthropic", "claude-sonnet-5")
embedder = AIFactory.create_embedding("jina", "jina-embeddings-v3")
reranker = AIFactory.create_reranker("voyage", "rerank-2", config={"normalize_scores": False})
speaker = AIFactory.create_text_to_speech("elevenlabs", "eleven_multilingual_v2")
```

### Local/Cloud Hybrid

```python
from esperanto.factory import AIFactory

# Local models for privacy, cloud for specialized tasks
local_embedder = AIFactory.create_embedding("transformers", "BAAI/bge-large-en-v1.5")
cloud_llm = AIFactory.create_language("openai", "gpt-4")

# Or all local
local_llm = AIFactory.create_language("ollama", "llama3.2")
local_embedder = AIFactory.create_embedding("ollama", "nomic-embed-text")
```

### Cost-Optimized Setup

```python
from esperanto.factory import AIFactory

# Free local models
llm = AIFactory.create_language("ollama", "llama3.2")
embedder = AIFactory.create_embedding("transformers", "BAAI/bge-base-en-v1.5")
reranker = AIFactory.create_reranker("transformers", "BAAI/bge-reranker-base")

# Or cost-effective cloud
cheap_llm = AIFactory.create_language("deepseek", "deepseek-chat")
```

## Provider Categories

### Cloud API Providers

Require API keys, pay-per-use:
- [OpenAI](./openai.md)
- [Anthropic](./anthropic.md)
- [Google GenAI](./google.md)
- [Groq](./groq.md)
- [Mistral](./mistral.md)
- [DeepSeek](./deepseek.md)
- [SiliconFlow](./siliconflow.md)
- [DashScope (Qwen)](./dashscope.md)
- [MiniMax](./minimax.md)
- [Perplexity](./perplexity.md)
- [xAI](./xai.md)
- [OpenRouter](./openrouter.md)
- [Novita](./novita.md) (OpenAI-compatible profile)
- [Z.ai](./zai.md)
- [PayPerQ (PPQ)](./ppq.md) (OpenAI-compatible profile)
- [Lokutor](./lokutor.md) (OpenAI-compatible profile, STT + TTS)
- [Eden AI](./edenai.md) (OpenAI-compatible profile)
- [Jina](./jina.md)
- [Voyage](./voyage.md)
- [Cohere](./cohere.md)
- [ElevenLabs](./elevenlabs.md)

### Cloud Enterprise Providers

Enterprise features, private deployment:
- [Azure OpenAI](./azure.md)
- [Vertex AI](./vertex.md)

### Local/Self-Hosted Providers

No API costs, privacy-focused:
- [Ollama](./ollama.md)
- [Transformers](./transformers.md)
- [oMLX](./omlx.md) (Apple Silicon MLX, OpenAI-compatible profile)
- [OpenAI-Compatible](./openai-compatible.md)

## Next Steps

- **Quick Start**: [docs/quickstart.md](../quickstart.md)
- **Configuration**: [docs/configuration.md](../configuration.md)
- **Capabilities**: [docs/capabilities/](../capabilities/)
- **Advanced Topics**: [docs/advanced/](../advanced/)

## See Also

- [Capability Guides](../capabilities/)
  - [Language Models](../capabilities/llm.md)
  - [Embeddings](../capabilities/embedding.md)
  - [Reranking](../capabilities/reranking.md)
  - [Speech-to-Text](../capabilities/speech-to-text.md)
  - [Text-to-Speech](../capabilities/text-to-speech.md)
