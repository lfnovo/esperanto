# oMLX

## Overview

oMLX is a local OpenAI-compatible inference server for MLX models on Apple Silicon.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ✅ | Any chat model your server has |
| Embeddings | ✅ | Any embedding model your server has |
| Reranking | ❌ | Not exposed through this profile |
| Speech-to-Text | ❌ | Not exposed through this profile |
| Text-to-Speech | ❌ | Not exposed through this profile |

**Official Documentation:** https://github.com/jundot/omlx

## Prerequisites

- A running oMLX server with at least one model
- No API key is needed by default

## Environment Variables

```bash
# Optional base URL override
OMLX_API_BASE="http://localhost:11435/v1"

# Optional, only if your server requires a key
OMLX_API_KEY="your-api-key"
```

**Default base URL:** `http://localhost:11435/v1`

oMLX itself listens on port 8000 by default, so either start it on port 11435 or
set `OMLX_API_BASE="http://localhost:8000/v1"`.

## Quick Start

```python
from esperanto.factory import AIFactory

# Create oMLX model
model = AIFactory.create_language("omlx", "your-model")

# Chat completion
messages = [{"role": "user", "content": "Explain quantum computing"}]
response = model.chat_complete(messages)
print(response.choices[0].message.content)

# Embeddings
embedder = AIFactory.create_embedding("omlx", "your-embedding-model")
vectors = embedder.embed(["Hello, world!"])
```

## Available Models

Pass the name of a model on your server; there is no default.
`AIFactory.get_provider_models("omlx")` is not supported yet.

## Features

### Streaming

```python
model = AIFactory.create_language("omlx", "your-model")

for chunk in model.chat_complete(messages, stream=True):
    print(chunk.choices[0].delta.content, end="")
```

### Async Support

```python
response = await model.achat_complete(messages)
vectors = await embedder.aembed(["Hello, world!"])
```

## Configuration

```python
# With custom base URL
model = AIFactory.create_language(
    "omlx", "your-model",
    config={"base_url": "http://localhost:8000/v1"}
)
```
