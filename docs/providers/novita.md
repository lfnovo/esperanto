# Novita

## Overview

Novita is a pay-as-you-go gateway to many open-source language models through a single OpenAI-compatible API.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ✅ | Open-source models (default `moonshotai/kimi-k2.5`) |
| Embeddings | ❌ | Not exposed through this profile |
| Reranking | ❌ | Not exposed through this profile |
| Speech-to-Text | ❌ | Not exposed through this profile |
| Text-to-Speech | ❌ | Not exposed through this profile |

**Official Documentation:** https://novita.ai/docs

## Prerequisites

### Account Requirements
- Novita account at https://novita.ai/
- API key with credits

### Getting API Keys
1. Visit https://novita.ai/settings/key-management
2. Create and copy your API key

## Environment Variables

```bash
# Novita API key (required)
NOVITA_API_KEY="your-api-key"

# Optional base URL override
NOVITA_BASE_URL="https://api.novita.ai/openai"
```

**Default base URL:** `https://api.novita.ai/openai`

## Quick Start

```python
from esperanto.factory import AIFactory

# Create Novita model
model = AIFactory.create_language("novita", "moonshotai/kimi-k2.5")

# Chat completion
messages = [{"role": "user", "content": "Explain quantum computing"}]
response = model.chat_complete(messages)
print(response.choices[0].message.content)
```

## Available Models

Choose an explicit model ID from the [Novita catalog](https://novita.ai/models).
`AIFactory.get_provider_models("novita")` lists the ones your key can use.

## Features

### Streaming

```python
model = AIFactory.create_language("novita", "moonshotai/kimi-k2.5")

for chunk in model.chat_complete(messages, stream=True):
    print(chunk.choices[0].delta.content, end="")
```

### JSON Mode

```python
model = AIFactory.create_language(
    "novita", "moonshotai/kimi-k2.5",
    config={"structured": {"type": "json_object"}}
)
```

### Async Support

```python
response = await model.achat_complete(messages)
```

## Configuration

```python
# With explicit API key
model = AIFactory.create_language(
    "novita", "moonshotai/kimi-k2.5",
    config={"api_key": "your-key"}
)

# With custom base URL
model = AIFactory.create_language(
    "novita", "moonshotai/kimi-k2.5",
    config={"api_key": "your-key", "base_url": "https://api.novita.ai/openai"}
)
```
