# Lokutor

## Overview

[Lokutor](https://lokutor.com) (Lokutor) is an OpenAI-compatible API for text to speech and speech to text. It exposes OpenAI's request bodies under `/v1/audio/speech` and `/v1/audio/transcriptions`, and accepts the model names `tts-1` and `whisper-1`. Speech is supported in English, Spanish, Catalan, Galician, Basque, Portuguese, French, Italian, German, Dutch, Polish, Romanian, and Russian; voices can be listed without a key (`GET /v1/audio/voices`), and OpenAI's voice names are accepted too. Output formats are mp3, opus, wav, and pcm; requests are not streamed (each request returns the whole file).

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ❌ | Not available |
| Embeddings | ❌ | Not available |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | OpenAI-compatible `/v1/audio/transcriptions`, default `whisper-1` |
| Text-to-Speech | ✅ | OpenAI-compatible `/v1/audio/speech`, default `tts-1` |

> The modalities the profile declares resolve under the `lokutor` profile — `create_speech_to_text` and `create_text_to_speech` — all against `https://api.lokutor.com/v1` with `LOKUTOR_API_KEY`. Pass a `model_name` to pick a specific model per capability; omit it to use the defaults above.

**Official Documentation:** https://docs.lokutor.com/integrations/openai-compatible

## Prerequisites

### Account Requirements
- A Lokutor account (new accounts get $5 of credit with no card)
- An API key from the Lokutor dashboard

### Getting API Keys
1. Visit https://lokutor.com and sign in
2. Open the API keys section of your account
3. Create a key and copy it

## Environment Variables

```bash
# Lokutor API key (required)
LOKUTOR_API_KEY="sk-..."

# Custom base URL (optional)
LOKUTOR_BASE_URL="https://api.lokutor.com/v1"
```

**Default base URL:** `https://api.lokutor.com/v1`

## Quick Start

```python
from esperanto.factory import AIFactory

# Text-to-speech
speaker = AIFactory.create_text_to_speech("lokutor", "tts-1")

# Speech-to-text
transcriber = AIFactory.create_speech_to_text("lokutor", "whisper-1")
```

Omit the model name to use the profile defaults (`tts-1` for TTS, `whisper-1` for STT).

## Configuration

```python
# With explicit API key
model = AIFactory.create_text_to_speech(
    "lokutor", "tts-1",
    config={"api_key": "your-key"}
)

# With custom base URL
model = AIFactory.create_speech_to_text(
    "lokutor", "whisper-1",
    config={"base_url": "https://api.lokutor.com/v1"}
)
```

## Notes

- The `lokutor` profile declares only the `speech_to_text` and `text_to_speech` capabilities; requesting the `language` modality with provider `lokutor` raises a capability error.
- The endpoint is OpenAI-compatible, so all standard Esperanto STT/TTS features (input/output formats, voice selection, timeouts) work through the shared `openai-compatible` implementation.
