# Google (GenAI)

## Overview

Google provides access to Gemini models for language tasks, embeddings with native task optimization, speech-to-text audio transcription, and text-to-speech through the Generative AI API.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ✅ | Gemini 3.8 Flash, Gemini 3.5 Flash-Lite |
| Embeddings | ✅ | text-embedding-004 with native task types |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | Gemini audio transcription (gemini-3.5-flash-lite) |
| Text-to-Speech | ✅ | 30+ unique voices with personalities |

**Official Documentation:** https://ai.google.dev/docs

## Prerequisites

### Account Requirements
- Google account
- Google AI Studio access (https://makersuite.google.com/app/apikey)
- API key for Generative AI

### Getting API Keys
1. Visit https://makersuite.google.com/app/apikey
2. Click "Create API Key"
3. Copy and store the key securely

## Environment Variables

```bash
# Google API key (required) - either variable works
GOOGLE_API_KEY="AIza..."
# or
GEMINI_API_KEY="AIza..."

# Optional: Override base URL (useful for network restrictions or proxies)
# GEMINI_API_BASE_URL="https://generativelanguage.googleapis.com"
```

**Custom Base URL:**
The `base_url` argument (or `config={"base_url": ...}`) and the `GEMINI_API_BASE_URL` environment variable override the default Gemini API endpoint. This is useful when:
- The default endpoint is not accessible in your network
- You need to use a proxy or alternative routing
- You're testing with a mock or staging environment

`base_url` is the full prefix including the API version (for example `https://custom-proxy.com/v1beta`) and wins over the environment variable. `GEMINI_API_BASE_URL` is a host only; Esperanto appends `/v1beta` to it.

**Variable Priority:**
1. Direct parameter in code (`api_key="..."`)
2. Environment variable (`GOOGLE_API_KEY` or `GEMINI_API_KEY`)

## Quick Start

### Via Factory (Recommended)

```python
from esperanto.factory import AIFactory

# Language model
model = AIFactory.create_language("google", "gemini-3.5-flash-lite")

# Embedding model
embedder = AIFactory.create_embedding("google", "text-embedding-004")

# Text-to-speech
speaker = AIFactory.create_text_to_speech("google", "gemini-3.1-flash-tts-preview")
```

### Direct Instantiation

```python
from esperanto.providers.llm.google import GoogleLanguageModel
from esperanto.providers.embedding.google import GoogleEmbeddingModel
from esperanto.providers.tts.google import GoogleTextToSpeechModel

# Language model
llm = GoogleLanguageModel(
    api_key="your-api-key",
    model_name="gemini-3.5-flash-lite"
)

# Embedding model
embedder = GoogleEmbeddingModel(
    api_key="your-api-key",
    model_name="text-embedding-004"
)

# Text-to-speech
tts = GoogleTextToSpeechModel(
    api_key="your-api-key",
    model_name="gemini-3.1-flash-tts-preview"
)
```

## Capabilities

### Language Models (LLM)

Gemini accepts `system`, `user`, `assistant` and `tool` roles. Other roles
raise `ValueError`. Multiple system instructions are joined in order with a
blank line. Keep the assistant tool calls in history and pass their IDs as
`tool_call_id` so Esperanto can match each result to the correct function.
Keep each call's `metadata` as well: Gemini 2.5 and later need the thought signature
in it ([details](../features/tool-calling.md#google-gemini)).

A safety stop returns `finish_reason="content_filter"`, including a final
chunk without text. If Gemini blocks the prompt before generating a candidate,
the call raises `RuntimeError` with the block reason. For streams, handle this
error while iterating.

**Available Models:**
- **gemini-3.8-flash** - Current stable Flash, fast and capable
- **gemini-3.5-flash-lite** - Lowest cost and latency

**Configuration:**

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language(
    "google",
    "gemini-3.5-flash-lite",
    config={
        "temperature": 0.7,           # Randomness (0.0 - 2.0)
        "max_tokens": 1000,           # Maximum response length
        "top_p": 0.9,                 # Nucleus sampling
        "streaming": True,            # Enable streaming
        "structured": {"type": "json"}, # JSON mode
        "timeout": 60.0               # Request timeout
    }
)
```

**Example - Basic Chat:**

```python
from esperanto.factory import AIFactory

# Create model
model = AIFactory.create_language("google", "gemini-3.5-flash-lite")

# Chat completion
messages = [
    {"role": "user", "content": "Explain machine learning in simple terms."}
]

response = model.chat_complete(messages)
print(response.choices[0].message.content)
```

**Example - Streaming:**

```python
# Synchronous streaming
for chunk in model.chat_complete(messages, stream=True):
    print(chunk.choices[0].delta.content, end="", flush=True)

# Async streaming
import asyncio

async def stream_async():
    async for chunk in await model.achat_complete(messages, stream=True):
        print(chunk.choices[0].delta.content, end="", flush=True)

asyncio.run(stream_async())
```

**Example - JSON Mode:**

```python
model = AIFactory.create_language(
    "google",
    "gemini-3.5-flash-lite",
    config={"structured": {"type": "json"}}
)

messages = [{
    "role": "user",
    "content": "List three cities with their populations as JSON"
}]

response = model.chat_complete(messages)
# Response will be valid JSON
```

**Example - Schema Mode (`json_schema`):**

```python
from pydantic import BaseModel

class CityInfo(BaseModel):
    city: str
    country: str

model = AIFactory.create_language(
    "google",
    "gemini-3.5-flash-lite",
    config={
        "structured": {
            "type": "json_schema",
            "schema": CityInfo,
        }
    }
)

response = model.chat_complete([{"role": "user", "content": "Return one city and country"}])
print(response.content)      # raw JSON string
print(response.structured)   # validated CityInfo
```

**Schema mode note:** In Esperanto v1, `json_schema` mode is currently non-streaming (`stream=True` raises `ValueError`).

**Example - Custom Base URL:**

```python
# Use custom endpoint (for proxies or network restrictions)
import os
os.environ["GEMINI_API_BASE_URL"] = "https://custom-proxy.com"

model = AIFactory.create_language("google", "gemini-3.5-flash-lite")
# Will use custom base URL
```

### Embeddings

**Available Models:**

| Model | Dimensions | Best For |
|-------|------------|----------|
| **text-embedding-004** | 768 | Latest, highest quality |
| **embedding-001** | 768 | General purpose, stable |

**Native Task Types:**

Google has **native API support** for task optimization. The following task types map directly to Gemini API parameters:

```python
from esperanto.common_types.task_type import EmbeddingTaskType

# Task type mappings (native Gemini API support)
EmbeddingTaskType.RETRIEVAL_QUERY       → "RETRIEVAL_QUERY"
EmbeddingTaskType.RETRIEVAL_DOCUMENT    → "RETRIEVAL_DOCUMENT"
EmbeddingTaskType.SIMILARITY            → "SEMANTIC_SIMILARITY"
EmbeddingTaskType.CLASSIFICATION        → "CLASSIFICATION"
EmbeddingTaskType.CLUSTERING            → "CLUSTERING"
EmbeddingTaskType.CODE_RETRIEVAL        → "CODE_RETRIEVAL_QUERY"
EmbeddingTaskType.QUESTION_ANSWERING    → "QUESTION_ANSWERING"
EmbeddingTaskType.FACT_VERIFICATION     → "FACT_VERIFICATION"
```

**Configuration:**

```python
from esperanto.factory import AIFactory
from esperanto.common_types.task_type import EmbeddingTaskType

model = AIFactory.create_embedding(
    "google",
    "text-embedding-004",
    config={
        "task_type": EmbeddingTaskType.RETRIEVAL_QUERY,  # Native optimization
        "timeout": 60.0
    }
)
```

**Example - Basic Embeddings:**

```python
from esperanto.factory import AIFactory

# Create embedding model
model = AIFactory.create_embedding("google", "text-embedding-004")

# Generate embeddings
texts = ["Hello, world!", "Another text"]
response = model.embed(texts)

# Access embeddings
for i, vector in enumerate(response):
    print(f"Text {i}: {len(vector)} dimensions")
```

**Example - Task-Optimized Embeddings:**

```python
from esperanto.common_types.task_type import EmbeddingTaskType

# Optimize for search queries (native API support)
query_model = AIFactory.create_embedding(
    "google",
    "text-embedding-004",
    config={"task_type": EmbeddingTaskType.RETRIEVAL_QUERY}
)

# Optimize for document storage (native API support)
document_model = AIFactory.create_embedding(
    "google",
    "text-embedding-004",
    config={"task_type": EmbeddingTaskType.RETRIEVAL_DOCUMENT}
)

# Generate optimized embeddings
query_embedding = query_model.embed(["search query"])
doc_embeddings = document_model.embed(["document 1", "document 2"])
```

**Example - Fact Verification:**

```python
# Google-specific task type for fact-checking
fact_model = AIFactory.create_embedding(
    "google",
    "text-embedding-004",
    config={"task_type": EmbeddingTaskType.FACT_VERIFICATION}
)

statements = [
    "The Earth orbits the Sun",
    "Water boils at 100°C at sea level"
]

embeddings = fact_model.embed(statements)
```

**Example - Question Answering:**

```python
# Optimize for Q&A tasks
qa_model = AIFactory.create_embedding(
    "google",
    "text-embedding-004",
    config={"task_type": EmbeddingTaskType.QUESTION_ANSWERING}
)

questions = ["What is Python?", "How does photosynthesis work?"]
embeddings = qa_model.embed(questions)
```

### Speech-to-Text

Google's Speech-to-Text capability uses Gemini's audio transcription via the `generateContent` endpoint. **Note**: This is NOT Cloud Speech-to-Text API v2 Chirp 3, but Gemini's audio understanding feature which provides comparable transcription quality with simpler authentication.

**Supported Audio Formats:**
- MP3 (`.mp3`)
- WAV (`.wav`)
- AIFF (`.aiff`)
- AAC (`.aac`)
- OGG Vorbis (`.ogg`)
- FLAC (`.flac`)

**Default Model:** `gemini-3.5-flash-lite`

**Audio File Size Limits:**
- Request size limit: ~20MB total (including base64-encoded audio)
- For larger files (>20MB), you would need to use Google's Files API (not currently implemented)

**Basic Usage:**

```python
from esperanto.factory import AIFactory

# Create STT instance
model = AIFactory.create_speech_to_text(
    "google",
    "gemini-3.5-flash-lite"
)

# Transcribe audio file
response = model.transcribe("path/to/audio.mp3")
print(response.text)

# With language hint
response = model.transcribe(
    "path/to/audio.mp3",
    language="en"
)

# With custom prompt for guidance
response = model.transcribe(
    "path/to/audio.mp3",
    prompt="Focus on technical terminology"
)

# Async transcription
response = await model.atranscribe("path/to/audio.mp3")
```

**Using with BinaryIO:**

```python
# Transcribe from file-like object
with open("audio.mp3", "rb") as audio_file:
    response = model.transcribe(audio_file)
    print(response.text)
```

**Response Structure:**

```python
# TranscriptionResponse attributes
response.text       # Transcribed text
response.model      # Model used (e.g., "gemini-3.5-flash-lite")
response.language   # Language code (if provided in request)
```

**Important Notes:**
- The `language` parameter is optional and serves as a hint to improve accuracy
- The `prompt` parameter can guide the transcription focus (e.g., "medical terminology", "technical jargon")
- Audio is base64-encoded and sent inline with the request
- No streaming support (entire audio must be processed at once)
- Gemini supports 68+ languages but doesn't return detected language in response

**Timeout Configuration:**

```python
# Custom timeout (default is 300 seconds for STT)
model = AIFactory.create_speech_to_text(
    "google",
    "gemini-3.5-flash-lite",
    config={"timeout": 600.0}  # 10 minutes for large files
)
```

### Text-to-Speech

**Supported Models:**

- `gemini-3.1-flash-tts-preview` (default)
- `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts`
- `gemini-2.5-flash-preview-tts` and `gemini-2.5-pro-preview-tts` (legacy)

Every model returns `audio/wav`. Gemini 3.8 sends a complete WAV file, which Esperanto passes through unchanged. Older models send raw PCM, which Esperanto wraps in a WAV header.

**Available Voices:**

Google TTS provides 30+ unique voices with distinct personalities:

| Voice | Gender | Personality | Example Use Case |
|-------|--------|-------------|------------------|
| **achernar** | Female | Upbeat | Energetic content |
| **charon** | Male | Upbeat | Engaging narration |
| **kore** | Female | Informative | Educational content |
| **puck** | Male | Bright | Lively presentations |
| **sulafat** | Female | Knowledgeable | Expert explanations |
| **umbriel** | Male | Professional | Business content |
| **gacrux** | Female | Clear | Professional narration |
| **despina** | Female | Smooth/Gentle | Calm narration |
| **sadachbia** | Male | Smooth/Gentle | Soothing content |
| **algenib** | Male | Clear | Technical content |
| **enceladus** | Male | Bright/Energetic | Dynamic content |
| **leda** | Female | Engaging | Interactive content |
| **laomedeia** | Female | Informative | Tutorial content |
| **erinome** | Female | Smooth | Relaxing content |

**Configuration:**

```python
from esperanto.factory import AIFactory

speaker = AIFactory.create_text_to_speech(
    "google",
    "gemini-3.1-flash-tts-preview",
    config={
        "timeout": 300.0  # 5 minutes timeout
    }
)
```

**Example - Basic Speech Generation:**

```python
from esperanto.factory import AIFactory

# Create text-to-speech model
model = AIFactory.create_text_to_speech("google", "gemini-3.1-flash-tts-preview")

# Generate speech
response = model.generate_speech(
    text="Hello from Google Text-to-Speech!",
    voice="charon",  # Upbeat male voice
    output_file="greeting.wav"
)

print(f"Generated {len(response.audio_data)} bytes of audio")
```

**Example - Voice Customization:**

```python
# Professional female voice for business content
response = model.generate_speech(
    text="Welcome to our quarterly earnings call.",
    voice="gacrux",  # Clear, professional female
    output_file="business.wav"
)

# Energetic male voice for dynamic content
response = model.generate_speech(
    text="Get ready for an exciting journey!",
    voice="enceladus",  # Bright, energetic male
    output_file="energetic.wav"
)
```

**Example - Multi-Speaker Conversations:**

Google TTS supports creating dialogues with different voices for each speaker:

```python
# Define conversation with speaker names
conversation_text = """
Joe: Hi there! How are you doing today?
Jane: I'm doing great, thanks for asking! How about you?
Joe: I'm wonderful. Did you see the latest AI developments?
Jane: Yes! The multi-speaker TTS technology is really impressive.
"""

# Configure speakers with different voices
speaker_configs = [
    {"speaker": "Joe", "voice": "charon"},    # Male, upbeat voice
    {"speaker": "Jane", "voice": "kore"}      # Female, informative voice
]

# Generate multi-speaker audio
response = model.generate_multi_speaker_speech(
    text=conversation_text,
    speaker_configs=speaker_configs,
    output_file="conversation.wav"
)

print(f"Generated multi-speaker dialogue with {len(speaker_configs)} voices")
```

**Example - Async Multi-Speaker:**

```python
async def create_dialogue():
    model = AIFactory.create_text_to_speech("google", "gemini-3.1-flash-tts-preview")

    interview_text = """
    Interviewer: Welcome to our tech podcast. Today we're discussing AI.
    Expert: Thank you for having me. AI is transforming every industry.
    Interviewer: What's the most exciting development you've seen recently?
    Expert: Multi-modal AI that can understand and generate text, images, and audio.
    """

    speaker_configs = [
        {"speaker": "Interviewer", "voice": "puck"},     # Bright, engaging male
        {"speaker": "Expert", "voice": "sulafat"}        # Knowledgeable female
    ]

    response = await model.agenerate_multi_speaker_speech(
        text=interview_text,
        speaker_configs=speaker_configs,
        output_file="ai_interview.wav"
    )

    return response
```

## Advanced Features

### Native Task Optimization
Google embeddings have native API support for task types - no emulation needed:

```python
# All these task types are sent directly to Google's API
task_types = [
    EmbeddingTaskType.RETRIEVAL_QUERY,
    EmbeddingTaskType.RETRIEVAL_DOCUMENT,
    EmbeddingTaskType.SIMILARITY,
    EmbeddingTaskType.CLASSIFICATION,
    EmbeddingTaskType.CLUSTERING,
    EmbeddingTaskType.CODE_RETRIEVAL,
    EmbeddingTaskType.QUESTION_ANSWERING,
    EmbeddingTaskType.FACT_VERIFICATION
]

for task_type in task_types:
    model = AIFactory.create_embedding(
        "google",
        "text-embedding-004",
        config={"task_type": task_type}
    )
```

### Custom Base URL
Override the default API endpoint per model with `base_url`, which includes the API version:

```python
model = AIFactory.create_language(
    "google",
    "gemini-3.5-flash-lite",
    config={"base_url": "https://custom-proxy.com/v1beta"},
)
```

Or for every Google provider with `GEMINI_API_BASE_URL`, which takes a host and gets `/v1beta` appended:

```python
import os

# Set custom base URL
os.environ["GEMINI_API_BASE_URL"] = "https://custom-proxy.com"

# All Google providers will use https://custom-proxy.com/v1beta
model = AIFactory.create_language("google", "gemini-3.5-flash-lite")
embedder = AIFactory.create_embedding("google", "text-embedding-004")
```

An explicit `base_url` wins over `GEMINI_API_BASE_URL`.

### Timeout Configuration
Customize request timeouts:

```python
# LLM with custom timeout
model = AIFactory.create_language(
    "google",
    "gemini-3.5-flash-lite",
    config={"timeout": 120.0}  # 2 minutes
)

# Embedding with custom timeout
embedder = AIFactory.create_embedding(
    "google",
    "text-embedding-004",
    config={"timeout": 90.0}  # 1.5 minutes
)
```

### LangChain Integration
Convert to LangChain models:

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language("google", "gemini-3.5-flash-lite")
langchain_model = model.to_langchain()

# Use with LangChain
response = langchain_model.invoke("Hello!")
print(response.content)
```

When `structured` is set, `to_langchain()` forwards Gemini-native structured params (`response_mime_type`, and `response_schema` for `json_schema` mode).

## Troubleshooting

### Common Errors

**Authentication Error:**
```
Error: Invalid API key
```
**Solution:** Verify your API key is correct and active in Google AI Studio.

**Rate Limit Error:**
```
Error: Quota exceeded
```
**Solution:** Check your quota in Google AI Studio and request an increase if needed.

**Network Error with Base URL:**
```
Error: Failed to connect to endpoint
```
**Solution:** Check `GEMINI_API_BASE_URL` is correctly set or remove it to use default.

**Timeout Error:**
```
Error: Request timed out
```
**Solution:** Increase the timeout configuration.

### Best Practices

1. **Use Native Task Types:** Take advantage of Google's native task optimization for embeddings.

2. **Choose Right Voice:** Select voices that match your content's tone and audience.

3. **Multi-Speaker Content:** Use multi-speaker feature for dialogues and conversations.

4. **API Key Security:** Always use environment variables for API keys in production.

5. **Custom Base URL:** Only set `GEMINI_API_BASE_URL` when you need to use a proxy or alternative routing.

## See Also

- [Language Models Guide](../capabilities/llm.md)
- [Embeddings Guide](../capabilities/embedding.md)
- [Text-to-Speech Guide](../capabilities/text-to-speech.md)
- [OpenAI Provider](./openai.md)
- [Anthropic Provider](./anthropic.md)
- [Azure Provider](./azure.md)
