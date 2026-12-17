# Lokutor

## Overview

[Lokutor](https://lokutor.com) is an OpenAI-compatible API for text-to-speech and speech-to-text. It exposes OpenAI-style request bodies under `/v1/audio/speech` and `/v1/audio/transcriptions`, and accepts the model names `tts-1` and `whisper-1`. Speech is supported in English, Spanish, Catalan, Galician, Basque, Portuguese, French, Italian, German, Dutch, Polish, Romanian, and Russian; voices can be listed without a key (`GET /v1/audio/voices`), and OpenAI's voice names are accepted too.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ❌ | Not available |
| Embeddings | ❌ | Not available |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | OpenAI-compatible `/v1/audio/transcriptions`, default `whisper-1` (WAV input) |
| Text-to-Speech | ✅ | OpenAI-compatible `/v1/audio/speech`, default `tts-1` (WAV output) |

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
- The endpoint is OpenAI-compatible and uses Esperanto's shared `openai-compatible` STT/TTS implementation, so it is intended to accept OpenAI-style request bodies. That intended behavior has not been verified against Lokutor's live endpoint in this integration — it is covered only by mocked unit tests. Timeouts follow the shared adapter behavior. Lokutor's API documents streaming responses and multiple audio formats; the current Esperanto integration buffers the full response.
- Lokutor profile overrides (these differ from the shared adapter defaults): STT input is validated as WAV only, and an unnamed audio stream is sent as `audio.wav`; TTS output is forced to WAV — any requested `response_format` other than `wav` (including the shared adapter's `mp3` default) is replaced with `wav`, `content_type` reflects the WAV bytes, and an `output_file` whose extension does not match the resolved format is rejected; and when no voice is specified (`voice="default"`), the profile sends `alloy` instead of the shared adapter's default voice (an explicitly requested voice is passed through).
