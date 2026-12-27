# Eden AI

## Overview

[Eden AI](https://www.edenai.co) is a European AI gateway that exposes language and embedding models from many labs (OpenAI, Anthropic, Google, Mistral, Cohere, DeepSeek, Qwen, and more) through a single OpenAI-compatible API and one key.

**Two endpoints, one API surface and one key:**

| Endpoint | What it serves |
|----------|----------------|
| `https://api.edenai.run/v3` | the default, serves the full catalog |
| `https://api.eu.edenai.run/v3` | documented by Eden AI as keeping inference inside the EU ([governance](https://www.edenai.co/docs/v3/data-governance/eu-endpoint)) |

Switching is a base URL change. Each endpoint has its own catalog, so pass a model `id` from the listing of the endpoint and modality you are using, exactly as the listing returns it.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ✅ | OpenAI-compatible `/chat/completions` (default `gpt-5.5`) |
| Embeddings | ✅ | OpenAI-compatible `/embeddings` (default `mistral-embed`) |
| Reranking | ❌ | Not exposed through this profile |
| Speech-to-Text | ❌ | Not exposed through this profile |
| Text-to-Speech | ❌ | Not exposed through this profile |

> Both capabilities resolve under the `edenai` profile, `create_language` and
> `create_embedding`, against `https://api.edenai.run/v3` with `EDENAI_API_KEY`.
> Pass a `model_name` to pick a specific model; omit it to use the defaults above.

**Official Documentation:** https://www.edenai.co/docs

## Prerequisites

### Account Requirements
- An Eden AI account
- An API key from the Eden AI dashboard

### Getting API Keys
1. Visit https://www.edenai.co and sign in
2. Open the API keys section of your account
3. Create a key (it looks like `sk-eden-...`) and copy it

## Environment Variables

```bash
# Eden AI API key (required)
EDENAI_API_KEY="sk-eden-..."

# Custom base URL (optional). Set this to the EU endpoint to keep
# inference inside the EU.
EDENAI_BASE_URL="https://api.eu.edenai.run/v3"
```

**Default base URL:** `https://api.edenai.run/v3`

## Quick Start

```python
from esperanto.factory import AIFactory

# Create an Eden AI model
model = AIFactory.create_language("edenai", "gpt-5.5")

# Chat completion
messages = [{"role": "user", "content": "Explain quantum computing"}]
response = model.chat_complete(messages)
print(response.choices[0].message.content)
```

### Embeddings

```python
embedder = AIFactory.create_embedding("edenai", "mistral-embed")
vectors = embedder.embed(["Eden AI is a European AI gateway"])
```

Embedding models are listed on their own endpoint, `/v3/embeddings/models`.
Discovery queries both, so filter by modality rather than assuming one listing
holds everything:

```python
llms = AIFactory.get_provider_models("edenai", model_type="language")
embedders = AIFactory.get_provider_models("edenai", model_type="embedding")
```

See https://www.edenai.co/docs/v3/llms/embeddings.

### EU endpoint

```python
model = AIFactory.create_language(
    "edenai", "mistral-large-latest",
    config={"base_url": "https://api.eu.edenai.run/v3"}
)
```

> Both profile defaults resolve here too, so `EDENAI_BASE_URL` alone is enough.
> For any other model, pick an id from this endpoint's own listing:
>
> ```python
> AIFactory.get_provider_models(
>     "edenai",
>     model_type="embedding",
>     base_url="https://api.eu.edenai.run/v3",
> )
> ```
>
> See https://www.edenai.co/docs/v3/data-governance/eu-endpoint.

## Available Models

Pass the `id` returned by `GET https://api.edenai.run/v3/models` for chat, or by
`GET https://api.edenai.run/v3/embeddings/models` for embeddings, unchanged. A few
examples:

| Model | Vendor | Best For |
|-------|--------|----------|
| `gpt-5.5` | OpenAI | General-purpose chat (default) |
| `gpt-5-mini` | OpenAI | Fast, cost-effective tasks |
| `claude-sonnet-5.5` | Anthropic | Balanced performance, long context |
| `mistral-large-latest` | Mistral | Available on the EU endpoint |
| `mistral-embed` | Mistral | Embeddings (default), available on both endpoints |
| `text-embedding-3-small` | OpenAI | Embeddings, default endpoint |

> The catalog changes frequently. Use `AIFactory.get_provider_models("edenai")`
> to discover what is currently available, optionally with
> `model_type="language"` or `model_type="embedding"` to query a single
> listing. Neither listing requires authentication.

## Features

### Streaming

```python
model = AIFactory.create_language("edenai", "gpt-5.5")

for chunk in model.chat_complete(messages, stream=True):
    print(chunk.choices[0].delta.content, end="")
```

### JSON Mode

```python
model = AIFactory.create_language(
    "edenai", "gpt-5.5",
    config={"structured": {"type": "json_object"}}
)
```

> Eden AI forwards `response_format` to the selected model, so support depends on
> that model rather than on the gateway.

### Tool Calling

```python
from esperanto.common_types import Tool, ToolFunction

tools = [
    Tool(function=ToolFunction(
        name="get_weather",
        description="Get weather for a city",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    ))
]

response = model.chat_complete(messages, tools=tools)
```

### Async Support

```python
response = await model.achat_complete(messages)
```

## Configuration

```python
# With explicit API key
model = AIFactory.create_language(
    "edenai", "gpt-5.5",
    config={"api_key": "your-key"}
)

# With custom base URL
model = AIFactory.create_language(
    "edenai", "gpt-5.5",
    config={"base_url": "https://api.eu.edenai.run/v3"}
)
```

## Notes

- Eden AI exposes an OpenAI-compatible endpoint (`/chat/completions`, `/embeddings`, `/models`) under `https://api.edenai.run/v3`, so the standard Esperanto LLM features (streaming, tool calling, JSON mode) work with models that support them.
- Because Eden AI aggregates many vendors, feature support (JSON mode, tool calling, reasoning) depends on the specific model you select, not on Eden AI itself. Some upstream vendors do not report a context window, in which case `context_window` is `None`.
- Pass the `id` exactly as the listing returns it, for the endpoint and the modality you are using.
- `AIFactory.get_provider_models("edenai")` lists the catalog. The listing endpoint is public, so it works without a key, which makes it convenient to check availability before configuring anything.
