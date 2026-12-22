# Gradium

## Overview

Gradium provides low-latency text-to-speech and speech-to-text in 15 languages. Besides single-voice speech, its Full-Duplex TTS model voices a whole dialogue in one session: two or three voices generated together, each speaker hearing the others, so they can answer quickly, overlap and react to each other.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ❌ | Not available |
| Embeddings | ❌ | Not available |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | `default` model, REST `POST /speech/asr`. **PCM WAV or Ogg Opus input only** (no MP3, M4A, ...) |
| Text-to-Speech | ✅ | `default` (one voice) and multi-speaker dialogue (`full-duplex-tts`) |

**Official Documentation:** https://docs.gradium.ai

## Prerequisites

- A Gradium account and API key. Full-Duplex TTS (multi-speaker dialogue) is available on every Gradium plan.

## Environment Variables

```bash
# Gradium API key (required)
GRADIUM_API_KEY="your-api-key"

# Optional: base URL, e.g. a regional endpoint (default https://api.gradium.ai/api)
GRADIUM_BASE_URL="https://eu.api.gradium.ai/api"
```

## Text-to-Speech

### One voice

```python
from esperanto.factory import AIFactory

model = AIFactory.create_text_to_speech("gradium")  # model "default"
response = model.generate_speech(
    text="Hello from Gradium!",
    voice="Bla6SbVMczYnOhfK",  # a catalog voice id
    output_file="hello.wav",
)
```

Keyword arguments:

| Parameter | Type | Description |
|-----------|------|-------------|
| `response_format` | str | `wav` (default), `pcm` (48 kHz s16le mono) or `opus` (Ogg). Gradium's own name, `output_format`, is accepted too. Other formats (`mp3`, ...) raise `ValueError` |
| `json_config` | dict | Gradium voice settings, e.g. `{"padding_bonus": -1}` (faster) or `{"temp": 0.3}` |

`available_voices` lists the catalog and your custom voices.

### Multi-speaker dialogue

```python
model = AIFactory.create_text_to_speech("gradium", "full-duplex-tts")
response = model.generate_multi_speaker_speech(
    text="Ada: Welcome back to the show.\nBen: Glad to be here.",
    speaker_configs=[
        {"speaker": "Ada", "voice": "Bla6SbVMczYnOhfK"},
        {"speaker": "Ben", "voice": "2rvLkgYrTjtRKncj"},
    ],
    output_file="dialogue.wav",
)
print(response.metadata)  # {"request_id": ..., "silent_speakers": [...]}
```

- Two or three speakers; the first configured speaker is speaker 0. Any other count raises `ValueError` before connecting (with a single voice, Gradium would make up the second one).
- The model is the `model_name` kwarg if given, else the instance's model, else `full-duplex-tts` (when the instance uses the one-voice `default`).
- The whole dialogue is one session (speakers only hear each other within a session). Session length and the number of concurrent sessions depend on your Gradium plan (from 3 minutes and one session on Free to 60 minutes and ten on L; see [Full-Duplex TTS limits](https://docs.gradium.ai/guides/full-duplex-tts#price-and-limits)). For long episodes, Gradium recommends splitting the script at natural breaks and voicing each part in its own call with the same voices and settings.
- The result is WAV (48 kHz, 16-bit, mono), held in memory: about 345 MB per hour of audio. `metadata["silent_speakers"]` lists zero-based indices into `speaker_configs` of speakers that spoke no words, which usually means a line went to the wrong speaker.
- A line naming a speaker that isn't in `speaker_configs`, a non-empty line without a `Speaker:` prefix, or an empty turn (`Ada:`) raises `ValueError` rather than being dropped. Blank lines are ignored.
- Gradium script markup in the text (`[emotion]` tags, `word[[reaction]]` backchannels, `**emphasis**`, `<break time="1s"/>`) is passed through. Malformed markup ends the session with an error, so escape square brackets in text you don't control. A line ending in a hyphen (`I took the window seat-`) lets the next speaker interrupt. See Gradium's [writing tips](https://docs.gradium.ai/guides/full-duplex-tts#write-lines-that-sound-natural).

Redirects are never followed (they would carry the API key to another host); `HTTP(S)_PROXY` settings are honoured. The sync method runs the async implementation on its own event loop in a worker thread.

Keyword arguments: `model_name`, `json_config` (dict; see below), `idle_timeout` (seconds without a server message, default 120), `max_audio_seconds` (default 3600, the longest session any plan allows), `capacity_retries` (default 2) and `capacity_backoff` (seconds, default 10). A session rejected for lack of capacity raises `GradiumCapacityError` once the retries are used up.

`json_config` settings for dialogue:

| Key | Range | Effect |
|-----|-------|--------|
| `turn_gap` | 0 to 250 (steps of 80 ms) | Longest a speaker waits before replying. `4` gives quick replies, `20` a calm exchange; unset is about 0.55 s. |
| `padding_bonus` | -2 to 5 | Pauses within a turn. Gradium suggests `-0.75` for dialogue, and between `-0.75` and `0` for long sessions. |

`separate_output_streams` is refused with `ValueError`: this method returns one mixed track.

## Speech-to-Text

### Accepted audio formats

Gradium STT takes **PCM WAV** (16, 24 or 32-bit) or **Ogg Opus** only. Unlike most other speech-to-text providers, MP3, M4A, FLAC, WebM and non-PCM WAV (mu-law, A-law, float) are **not** accepted: Esperanto raises `ValueError` before sending anything, so code that works with another provider's MP3 input fails here. Esperanto does not convert audio; do it first, for example:

```bash
ffmpeg -i in.mp3 -c:a libopus out.opus      # Ogg Opus (small)
ffmpeg -i in.mp3 -c:a pcm_s16le out.wav     # PCM WAV
```

The format is detected from the content, not the file name. See Gradium's [audio format limits](https://docs.gradium.ai/guides/limits).

### Transcribing

```python
model = AIFactory.create_speech_to_text("gradium")
result = model.transcribe("interview.wav", language="en")
print(result.text)
for segment in result.segments or []:
    print(segment.start, segment.end, segment.text)
```

- `language` is an ISO 639-1 code (a BCP-47 tag such as `en-US` is reduced to `en`). Without it, Gradium detects the language and `result.language` stays `None`.
- `prompt` is not supported and is ignored.
- `language` must be well formed: `"en "` raises `ValueError`.
- `audio_file` is a path (`str` or `pathlib.Path`) or a binary file object.
- `duration` and `usage.input_seconds` are computed from the audio container (the WAV `data` chunk size, or the granule position of the last Ogg page), since Gradium reports no usage. Gradium bills speech-to-text per second of audio transcribed (2 credits per second); see [Credits](https://docs.gradium.ai/guides/credits) and [Pricing](https://gradium.ai/pricing).

## Errors

API errors raise `RuntimeError("Gradium API error: ...")` with Gradium's message and, when available, its session id. REST requests are not retried. Redirects are logged and never followed.

The `timeout` config (or `ESPERANTO_TTS_TIMEOUT` / `ESPERANTO_STT_TIMEOUT`) applies to REST calls and to opening the multi-speaker WebSocket. Once that session is open, `idle_timeout` and `max_audio_seconds` govern it instead.
