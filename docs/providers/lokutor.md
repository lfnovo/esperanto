# Lokutor

## Overview

[Lokutor](https://lokutor.com) is an OpenAI-compatible API for text-to-speech and speech-to-text. It exposes OpenAI-style request bodies under `/v1/audio/speech` and `/v1/audio/transcriptions`, and accepts the model names `tts-1` and `whisper-1`. Speech is supported in English, Spanish, Catalan, Galician, Basque, Portuguese, French, Italian, German, Dutch, Polish, Romanian, and Russian; voices can be listed without a key (`GET /v1/audio/voices`), and OpenAI's voice names are accepted too.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ❌ | Not available |
| Embeddings | ❌ | Not available |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | OpenAI-compatible `/v1/audio/transcriptions`, default `whisper-1` (`flac`, `mp3`, `m4a`, `ogg`, `wav`, `webm`) |
| Text-to-Speech | ✅ | OpenAI-compatible `/v1/audio/speech`, default `tts-1` (`mp3`, `opus`, `wav`, `pcm`) |

> The modalities the profile declares resolve under the `lokutor` profile (`create_speech_to_text` and `create_text_to_speech`) against `https://api.lokutor.com/v1` with `LOKUTOR_API_KEY`. Pass a `model_name` to pick a specific model per capability, or omit it to use the defaults above.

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
export LOKUTOR_API_KEY="<your-api-key>"

# Custom base URL (optional)
export LOKUTOR_BASE_URL="https://api.lokutor.com/v1"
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

- The `lokutor` profile declares only the `speech_to_text` and `text_to_speech` capabilities; requesting an undeclared modality such as `language` or `embedding` raises `ProviderCapabilityError`.
- The endpoint uses Esperanto's shared `openai-compatible` STT and TTS adapters directly, with no provider-specific overrides.
- `/v1/audio/speech` supports `mp3`, `opus`, `wav`, and `pcm` output formats, and `/v1/audio/transcriptions` accepts `flac`, `mp3`, `m4a`, `ogg`, `wav`, and `webm` inputs.
