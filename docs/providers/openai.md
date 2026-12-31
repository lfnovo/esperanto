# OpenAI

## Overview

OpenAI provides access to GPT models, Whisper speech recognition, text-to-speech, and embeddings through their comprehensive API platform.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ✅ | GPT-4o, o1, o3, GPT-3.5 |
| Embeddings | ✅ | text-embedding-3-small/large, ada-002 |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | Whisper models |
| Text-to-Speech | ✅ | Realtime models (`gpt-realtime-2.1-mini`); TTS-1, TTS-1-HD (retire on 2027-01-06) |

**Official Documentation:** https://platform.openai.com/docs

## Prerequisites

### Account Requirements
- OpenAI account (sign up at https://platform.openai.com)
- API key with billing enabled

### Getting API Keys
1. Visit https://platform.openai.com/api-keys
2. Click "Create new secret key"
3. Copy and store the key securely (it won't be shown again)

## Environment Variables

```bash
# OpenAI API key (required)
OPENAI_API_KEY="sk-..."
```

**Variable Priority:**
1. Direct parameter in code (`api_key="..."`)
2. Environment variable (`OPENAI_API_KEY`)

## Quick Start

### Via Factory (Recommended)

```python
from esperanto.factory import AIFactory

# Language model
model = AIFactory.create_language("openai", "gpt-4")

# Embedding model
embedder = AIFactory.create_embedding("openai", "text-embedding-3-small")

# Speech-to-text
transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")

# Text-to-speech
speaker = AIFactory.create_text_to_speech("openai", "tts-1")
```

### Direct Instantiation

```python
from esperanto.providers.llm.openai import OpenAILanguageModel
from esperanto.providers.embedding.openai import OpenAIEmbeddingModel
from esperanto.providers.stt.openai import OpenAISpeechToTextModel
from esperanto.providers.tts.openai import OpenAITextToSpeechModel

# Language model
llm = OpenAILanguageModel(
    api_key="your-api-key",
    model_name="gpt-4"
)

# Embedding model
embedder = OpenAIEmbeddingModel(
    api_key="your-api-key",
    model_name="text-embedding-3-small"
)

# Speech-to-text
stt = OpenAISpeechToTextModel(
    api_key="your-api-key",
    model_name="whisper-1"
)

# Text-to-speech
tts = OpenAITextToSpeechModel(
    api_key="your-api-key",
    model_name="tts-1"
)
```

## Capabilities

### Language Models (LLM)

**Available Models:**
- **gpt-5.4-mini** - Default when you name no model; supports tools and structured output
- **gpt-4o** - Latest GPT-4 Optimized model with vision capabilities
- **gpt-4-turbo** - Fast GPT-4 with 128K context window
- **gpt-4** - Original GPT-4 model
- **gpt-3.5-turbo** - Fast and cost-effective model
- **o1-preview** - Advanced reasoning model (o1 series)
- **o1-mini** - Lighter o1 model
- **o3-mini** - Latest o3 series model
- **GPT-6 family** (e.g. `gpt-6-luna`) - Uses the GPT-6 request parameter handling described below.

**Configuration:**

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language(
    "openai",
    "gpt-4",
    config={
        "temperature": 0.7,           # Randomness (0.0 - 2.0)
        "max_tokens": 1000,           # Maximum response length
        "top_p": 0.9,                 # Nucleus sampling
        "streaming": True,            # Enable streaming
        "structured": {"type": "json"}, # JSON mode
        "base_url": None,             # Custom endpoint (optional)
        "organization": None          # Organization ID (optional)
    }
)
```

**Reasoning models and sampling:**

Esperanto handles models whose names start with `o1`, `o3`, `o4` or `gpt-5`, and
the GPT-6 family, as reasoning models and does not use your `temperature` or
`top_p` with them. Native requests omit both. `to_langchain()` sends
`temperature=1` and omits `top_p`; for GPT-6 it omits both. If you set one to a
value other than Esperanto's default (`temperature=1.0`, `top_p=0.9`), it is
dropped with a `UserWarning` that names it, in `chat_complete()`,
`achat_complete()` and `to_langchain()`.

**GPT-6 request parameters:**

For GPT-6 model names (`gpt-6`, `gpt-6-*`, and `gpt-6.*`), Esperanto omits
`temperature` and `top_p` and maps `max_tokens` to `max_completion_tokens`.
This applies to native calls and `to_langchain()`, including the
OpenAI-compatible provider. GPT-6 messages retain their original roles.

Native calls omit the inherited default token limit of 850, as with the other
reasoning models. An explicit `max_tokens=850` (set on the model or passed per
call) is preserved and sent as `max_completion_tokens`; other configured limits
are preserved as well. The LangChain adapter keeps its
existing configured token limit, including the default of 850. Set `max_tokens`
to the limit you want when using `to_langchain()`.

**Example - Basic Chat:**

```python
from esperanto.factory import AIFactory

# Create model
model = AIFactory.create_language("openai", "gpt-4")

# Chat completion
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What's the capital of France?"}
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
    "openai",
    "gpt-4",
    config={"structured": {"type": "json"}}
)

messages = [{
    "role": "user",
    "content": "List three European capitals as JSON"
}]

response = model.chat_complete(messages)
# Response will be valid JSON
```

### Embeddings

**Available Models:**

| Model | Dimensions | Cost (per 1M tokens) | Best For |
|-------|------------|---------------------|----------|
| **text-embedding-3-small** | 1536 | $0.02 | General use, cost-effective |
| **text-embedding-3-large** | 3072 | $0.13 | Highest quality, complex tasks |
| **text-embedding-ada-002** | 1536 | $0.10 | Legacy, compatibility |

**Configuration:**

```python
from esperanto.factory import AIFactory

model = AIFactory.create_embedding(
    "openai",
    "text-embedding-3-large",
    config={
        "output_dimensions": 1024,  # Reduce from default 3072
        "timeout": 60.0  # Request timeout in seconds
    }
)
```

**Example - Basic Embeddings:**

```python
from esperanto.factory import AIFactory

# Create embedding model
embedder = AIFactory.create_embedding("openai", "text-embedding-3-small")

# Generate embeddings
texts = ["Hello, world!", "Another text"]
response = embedder.embed(texts)

# Access embeddings
for i, vector in enumerate(response):
    print(f"Text {i}: {len(vector)} dimensions")
    print(f"First 5 values: {vector[:5]}")
```

The OpenAI API has no task type setting, so `task_type` has no effect here, but an unknown value still raises `ValueError`. See [Task-Aware Embeddings](../advanced/task-aware-embeddings.md) for providers that support it.

**Example - Custom Dimensions:**

```python
# Reduce embedding size for performance
model = AIFactory.create_embedding(
    "openai",
    "text-embedding-3-large",
    config={"output_dimensions": 512}  # Down from 3072
)

embeddings = model.embed(["text"])
print(f"Dimensions: {len(embeddings[0])}")  # 512
```

### Speech-to-Text

**Available Models:**
- **whisper-1** - Latest Whisper model for speech recognition

**Configuration:**

```python
from esperanto.factory import AIFactory

transcriber = AIFactory.create_speech_to_text(
    "openai",
    "whisper-1",
    config={
        "timeout": 300.0  # 5 minutes for large files
    }
)
```

**Example - Basic Transcription:**

```python
from esperanto.factory import AIFactory

# Create speech-to-text model
model = AIFactory.create_speech_to_text("openai", "whisper-1")

# Transcribe from file path
response = model.transcribe("audio.mp3")
print(response.text)

# Transcribe from file object
with open("audio.mp3", "rb") as f:
    response = model.transcribe(f)
    print(response.text)
```

**Example - With Language and Context:**

```python
# Improve accuracy with language and context
response = model.transcribe(
    "podcast.mp3",
    language="en",  # Specify language
    prompt="This is a technical podcast about machine learning and AI"
)
print(response.text)
print(f"Language detected: {response.language}")
```

**Example - Async Transcription:**

```python
async def transcribe_async():
    model = AIFactory.create_speech_to_text("openai", "whisper-1")

    response = await model.atranscribe("meeting.wav")
    print(f"Transcription: {response.text}")
    print(f"Language: {response.language}")
```

**Example - Segments and Duration:**

OpenAI Whisper returns timestamped segments by default. Esperanto requests
`response_format=verbose_json` for Whisper models, so callers get them without
any extra configuration:

```python
response = model.transcribe("audio.mp3")

print(f"Duration: {response.duration:.2f}s")
print(f"Language: {response.language}")

if response.segments:
    for segment in response.segments:
        print(f"[{segment.start:.2f}s - {segment.end:.2f}s] {segment.text}")
        # Per-segment provider extras (avg_logprob, compression_ratio,
        # no_speech_prob, temperature, tokens, id, seek) live in metadata.
        if segment.metadata:
            confidence_signal = segment.metadata.get("avg_logprob")
            if confidence_signal is not None:
                print(f"  avg_logprob: {confidence_signal:.3f}")
```

> **Note:** `verbose_json` is a Whisper-only capability. The newer transcription
> models (`gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `gpt-transcribe`, …)
> reject it, so Esperanto sends `response_format=json` for them — they
> transcribe normally, but `response.segments` and `response.duration` come back
> as `None`. Use a Whisper model when you need timestamps.

### Text-to-Speech

> **OpenAI retires the `/audio/speech` models on 2027-01-06.** The `openai`
> provider serves two families of models, and the model you pass decides which
> OpenAI endpoint is used:
>
> - **Realtime models** (names containing `realtime`, for example
>   `gpt-realtime-2.1-mini`) go through the Realtime API. Use them for new code;
>   see [Realtime models](#realtime-models).
> - **Every other model** (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`) goes through
>   `/audio/speech`, and every call emits a `FutureWarning` about the
>   retirement. Models passed by name are sent as they are; once OpenAI turns one
>   off, OpenAI's own error is surfaced, and Esperanto does not switch to another
>   model.
>
> The factory needs a model: `AIFactory.create_text_to_speech("openai")` with no
> model raises a `ValueError` before any request. `OpenAITextToSpeechModel()`
> created directly with no model still uses `tts-1`. OpenRouter and
> OpenAI-compatible TTS share the `/audio/speech` request code and emit no
> warning.
>
> **Parameters by model family:**
>
> | | Realtime models | `/audio/speech` models |
> |---|---|---|
> | `response_format` | `mp3` (default, needs the `mp3` extra), `wav`, `pcm` | `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm` |
> | `speed` | 0.25 to 1.5 | 0.25 to 4.0 |
> | `instructions` | yes | `gpt-4o-mini-tts` only |
> | Voices | OpenAI's Realtime voices; `available_voices` is empty | the six listed below |
> | Other parameters | raise a `ValueError` | sent as given |

**Available Models:**
- **tts-1** - Standard quality, faster generation
- **tts-1-hd** - High quality, more natural sounding

**Available Voices:**
- **alloy** - Balanced, neutral voice
- **echo** - Male voice with clarity
- **fable** - British accent, storytelling tone
- **onyx** - Deep, authoritative male voice
- **nova** - Young, energetic female voice
- **shimmer** - Warm, expressive female voice

**Configuration:**

```python
from esperanto.factory import AIFactory

speaker = AIFactory.create_text_to_speech(
    "openai",
    "tts-1-hd",
    config={
        "timeout": 300.0  # 5 minutes timeout
    }
)
```

**Example - Basic Speech Generation:**

```python
from esperanto.factory import AIFactory

# Create text-to-speech model
model = AIFactory.create_text_to_speech("openai", "tts-1")

# Generate speech
response = model.generate_speech(
    text="Hello, world!",
    voice="alloy",
    output_file="greeting.mp3"
)

print(f"Generated {len(response.audio_data)} bytes of audio")
print(f"Content type: {response.content_type}")
```

**Example - Voice Customization:**

```python
# HD quality with speed control
model = AIFactory.create_text_to_speech("openai", "tts-1-hd")

response = model.generate_speech(
    text="This speech has custom speed settings",
    voice="nova",
    speed=1.2,  # Faster speech (0.25 to 4.0)
    output_file="fast_speech.mp3"
)
```

**Example - Multiple Voices:**

```python
# Generate greetings in different voices
voices = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]

for voice in voices:
    response = model.generate_speech(
        text=f"Hello from {voice}!",
        voice=voice,
        output_file=f"greeting_{voice}.mp3"
    )
    print(f"Generated {voice} greeting")
```

**Example - Async Generation:**

```python
async def generate_audio_async():
    model = AIFactory.create_text_to_speech("openai", "tts-1")

    response = await model.agenerate_speech(
        text="This is an async speech generation example",
        voice="shimmer",
        output_file="async_output.mp3"
    )
    print(f"Audio saved to async_output.mp3")
```

### Realtime models

OpenAI recommends `gpt-realtime-2.1-mini` as the replacement for the
`/audio/speech` models. It is served by the Realtime API over a WebSocket, but
you use it like any other model of the `openai` provider, with the same
`generate_speech` / `agenerate_speech` interface and `AudioResponse`. Each call
opens a Realtime session, sends the text with an instruction to read it word for
word, collects the audio and closes the session.

**Install:** the WebSocket client (`websockets`) is part of the base install.
MP3 output, the default format, needs the `mp3` extra:

```bash
pip install "esperanto[mp3]"
```

It installs [`lameenc`](https://pypi.org/project/lameenc/), a small MP3 encoder
with wheels for Windows, macOS and glibc Linux. It has no build for Alpine
(musl) Linux; there, use `response_format="wav"` or `"pcm"`, which need nothing
extra. Without the extra, an MP3 request raises an `ImportError` before
connecting that names the extra and these two formats.

**Models:** pass one explicitly, for example `gpt-realtime-2.1-mini`. Do not use
`gpt-realtime-mini`, which OpenAI retires on 2027-01-20.

**Voices:** the Realtime voices differ from the `/audio/speech` ones (`nova`, for
example, is not one of them), and OpenAI's list changes over time. Esperanto
keeps no copy of it: `available_voices` is empty, the voice name is sent as
given, and an unknown voice surfaces OpenAI's own error. Pass a voice from
OpenAI's Realtime documentation; the default is `alloy`.

**Output formats** (`response_format`): `mp3` (default, needs the `mp3` extra),
`wav`, and `pcm` (raw 16-bit mono at 24 kHz).

**Voice style:** two `/audio/speech` parameters are mapped onto the Realtime
session:

- `speed`: sent as the session's output speed. Realtime accepts 0.25 to 1.5
  (`/audio/speech` accepted up to 4.0); a value outside that range raises a
  `ValueError` before connecting.
- `instructions`: how the voice should sound (tone, accent, pace). It is added
  to the instruction to read the text word for word; the text itself is never
  sent as instructions.

Any other `/audio/speech` parameter raises a `ValueError` that names it.

```python
from esperanto.factory import AIFactory

speaker = AIFactory.create_text_to_speech("openai", "gpt-realtime-2.1-mini")

response = speaker.generate_speech(
    text="Hello, world!",
    voice="marin",
    output_file="greeting.mp3",  # needs the mp3 extra
)

# Async
async def generate_audio_async():
    return await speaker.agenerate_speech(
        text="Hello, world!",
        voice="alloy",
        response_format="wav",
        speed=1.2,
        instructions="Warm and calm, like a podcast host.",
    )
```

**Errors:** a wrong API key raises a `RuntimeError` without a
[`status_code`](../configuration.md#http-status-of-an-api-error). OpenAI accepts
the WebSocket connection first and then reports the key in an `error` event,
which has no HTTP status. If the connection itself is refused with a 4xx or 5xx,
the error has that `status_code`.

The provider reads `OPENAI_API_KEY`, and honours the usual timeout and SSL
configuration. The model is conversational: the instruction asks it to read the
text verbatim, but check the output for texts that look like questions or
instructions.

## Advanced Features

### Custom Base URL
Use a custom endpoint for OpenAI-compatible services:

```python
model = AIFactory.create_language(
    "openai",
    "gpt-4",
    config={
        "base_url": "https://custom-endpoint.com/v1",
        "api_key": "your-api-key"
    }
)
```

### Organization Support
For users with multiple organizations:

```python
model = AIFactory.create_language(
    "openai",
    "gpt-4",
    config={
        "organization": "org-xxxxxxxxxxxxx"
    }
)
```

### Timeout Configuration
Customize request timeouts:

```python
# LLM with custom timeout
model = AIFactory.create_language(
    "openai",
    "gpt-4",
    config={"timeout": 120.0}  # 2 minutes
)

# Embedding with custom timeout
embedder = AIFactory.create_embedding(
    "openai",
    "text-embedding-3-small",
    config={"timeout": 90.0}  # 1.5 minutes
)

# Speech-to-text with longer timeout
transcriber = AIFactory.create_speech_to_text(
    "openai",
    "whisper-1",
    config={"timeout": 600.0}  # 10 minutes for large files
)
```

### LangChain Integration
Convert to LangChain models:

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language("openai", "gpt-4")
langchain_model = model.to_langchain()

# Use with LangChain
response = langchain_model.invoke("Hello!")
print(response.content)
```

## Troubleshooting

### Common Errors

**Authentication Error:**
```
Error: Invalid API key
```
**Solution:** Verify your API key is correct and has billing enabled.

**Rate Limit Error:**
```
Error: Rate limit exceeded
```
**Solution:** Implement retry logic with exponential backoff or upgrade your plan.

**Context Length Exceeded:**
```
Error: This model's maximum context length is X tokens
```
**Solution:** Reduce the message history or use a model with a larger context window.

**Invalid Model Name:**
```
Error: The model 'xxx' does not exist
```
**Solution:** Check the model name spelling and ensure you have access to that model.

**Timeout Error:**
```
Error: Request timed out
```
**Solution:** Increase the timeout configuration or check your network connection.

### Audio Format Issues

**Supported Audio Formats (Speech-to-Text):**
- MP3, MP4, MPEG, MPGA, M4A, WAV, WEBM
- Maximum file size: 25 MB

**TTS Output Format:**
- MP3 format by default
- Configurable via `response_format` kwarg: `"mp3"`, `"opus"`, `"aac"`, `"flac"`, `"wav"`, `"pcm"`
- Stereo output
- 24kHz sample rate (tts-1) or 44.1kHz (tts-1-hd)

## See Also

- [Language Models Guide](../capabilities/llm.md)
- [Embeddings Guide](../capabilities/embedding.md)
- [Speech-to-Text Guide](../capabilities/speech-to-text.md)
- [Text-to-Speech Guide](../capabilities/text-to-speech.md)
- [Anthropic Provider](./anthropic.md)
- [Google Provider](./google.md)
