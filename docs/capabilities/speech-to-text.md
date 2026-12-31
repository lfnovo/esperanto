# Speech-to-Text (STT)

## Overview

Speech-to-Text models transcribe audio files into text. They support various audio formats, languages, and can include features like timestamp generation, speaker identification, and translation.

## Common Use Cases

- **Transcription**: Meeting notes, podcast transcripts, interview documentation
- **Voice Interfaces**: Voice commands, dictation, voice search
- **Content Accessibility**: Captions for videos, subtitles for media
- **Audio Analysis**: Call center analytics, compliance monitoring

## Interface

### Creating a Speech-to-Text Model

```python
from esperanto.factory import AIFactory

# Basic usage
transcriber = AIFactory.create_speech_to_text(
    provider="openai",
    model_name="whisper-1"
)

# With configuration
transcriber = AIFactory.create_speech_to_text(
    provider="groq",
    model_name="whisper-large-v3",
    config={
        "timeout": 300.0  # Longer timeout for large files
    }
)
```

### Core Methods

#### `transcribe(audio_file, language=None, prompt=None)`

Synchronous audio transcription from a file path or file object, returning a `TranscriptionResponse`.

```python
# From file path
transcript = transcriber.transcribe("/path/to/audio.mp3")
print(transcript.text)

# From file object
with open("/path/to/audio.mp3", "rb") as f:
    transcript = transcriber.transcribe(f)
print(transcript.text)
```

Providers that take a file name receive only its last part, `audio.mp3` here,
never your directories.

The format comes from the extension. Paths and file objects without one, such as
`io.BytesIO`, `tempfile.NamedTemporaryFile()` or the `.file` of a FastAPI
`UploadFile`, are treated as MP3 and sent as `audio.mp3`. For another format, set
the name yourself:

```python
import io

with open("/path/to/meeting.wav", "rb") as f:
    audio = io.BytesIO(f.read())
audio.name = "meeting.wav"
transcript = transcriber.transcribe(audio)
```

#### `atranscribe(audio_file, language=None, prompt=None)`

Asynchronous transcription (identical interface to `transcribe`).

```python
transcript = await transcriber.atranscribe("/path/to/audio.mp3")
print(transcript.text)
```

## Parameters

### Config Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `timeout` | float | 300.0 | Request timeout in seconds (STT operations take longer) |

### Method Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `audio_file` | str or file | Required | File path or file object to transcribe |
| `language` | str | None | Source language (ISO-639-1 code, e.g., "en", "es") |
| `prompt` | str | None | Optional context to guide transcription |

### Supported Audio Formats

Common supported formats (varies by provider):
- **MP3**: Most widely supported
- **WAV**: Uncompressed audio
- **M4A**: Apple audio format
- **FLAC**: Lossless compression
- **OGG**: Open format
- **WebM**: Web multimedia

## Response Structure

All STT providers return standardized `TranscriptionResponse` objects:

```python
transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")
response = transcriber.transcribe("audio.mp3")

response.text        # Transcribed text
response.language    # Detected or specified language
response.duration    # Audio duration in seconds (None if not reported)
response.segments    # Timestamped segments (None if not reported)
response.usage       # Usage statistics (None if not reported)
response.model       # Model name used
response.provider    # Provider name
```

### Verbose JSON Format

Whisper models on the OpenAI, Groq, Azure, OpenRouter and OpenAI-compatible
providers auto-opt-in to verbose JSON so that segments and duration are available on
the returned `TranscriptionResponse`. You don't need to pass any config. On OpenRouter
this depends on the upstream provider
([details](../providers/openrouter.md#speech-to-text-stt)):

```python
transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")
response = transcriber.transcribe("audio.mp3")

print(response.text)        # Full transcription
print(response.language)    # "english" (detected)
print(response.duration)    # 125.5 (seconds)

# Timestamped segments are populated automatically
if response.segments:
    for segment in response.segments:
        print(f"[{segment.start:.2f}s - {segment.end:.2f}s] {segment.text}")
        # Whisper-specific extras live in segment.metadata:
        # avg_logprob, compression_ratio, no_speech_prob, temperature, tokens, id, seek
```

Verbose JSON is a **Whisper-only** capability. The newer transcription models
served through the same endpoints (`gpt-4o-transcribe`, `gpt-4o-mini-transcribe`,
`gpt-transcribe`, …) reject it, so Esperanto sends `response_format=json` for
them: they transcribe normally, but `response.segments` and `response.duration`
come back as `None`. Reach for a Whisper model when you need timestamps, or
force the format explicitly:

```python
transcriber = AIFactory.create_speech_to_text(
    "azure", "prod-stt", config={"response_format": "verbose_json"}
)
```

On Azure and OpenAI-compatible servers, Esperanto recognizes a Whisper model by
"whisper" in the deployment or model name. If yours is named differently (e.g.
`my-finetune`), it gets `json`, so set `verbose_json` as above to get segments
and duration.

`response_format` must be a JSON format. `text`, `srt`, `vtt` and `lrc` raise a
`ValueError`: build subtitles from `response.segments` instead.

Mistral returns segments as well, except when you pass `language` to a model
older than Voxtral Transcribe 3 ([details](../providers/mistral_stt.md#iterating-over-segments)),
and exposes per-audio billing on
`response.usage.input_seconds`. Providers that don't return segments
(ElevenLabs, Google) leave `response.segments` as `None` — Esperanto never
synthesizes segments from text alone. If a provider returns a segment without its
start or end time, `response.segments` is `None` and Esperanto warns; the text is
still returned.

## Provider Selection

→ **See [Provider Comparison](../providers/README.md)** for detailed comparison and selection guide.

### Quick Provider Guide

- **OpenAI**: Industry standard Whisper model, excellent accuracy
- **Groq**: Fastest transcription, Whisper-based, low latency
- **Google**: Gemini audio transcription, supports multiple formats, simple API key auth
- **Azure**: Enterprise compliance, private deployment
- **ElevenLabs**: Specialized for voice, good multilingual support
- **OpenAI-Compatible**: Local Whisper deployment (faster-whisper, etc.)

## Examples

### Basic Transcription

```python
from esperanto.factory import AIFactory

transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")

# Transcribe audio file
transcript = transcriber.transcribe("meeting_recording.mp3")
print(transcript.text)
```

### With Language Specification

```python
transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")

transcript = transcriber.transcribe("spanish_audio.mp3", language="es")  # Spanish
print(transcript.text)
```

### With Context Prompt

```python
transcriber = AIFactory.create_speech_to_text("groq", "whisper-large-v3")

# Provide context for better accuracy
prompt = "This is a technical discussion about machine learning and neural networks."

transcript = transcriber.transcribe(
    "tech_talk.mp3",
    prompt=prompt
)
print(transcript.text)
```

### Google (Gemini) Transcription

```python
# Basic Gemini transcription
transcriber = AIFactory.create_speech_to_text("google", "gemini-3.5-flash-lite")

transcript = transcriber.transcribe("audio.mp3")
print(transcript.text)

# With language hint for better accuracy
transcript = transcriber.transcribe(
    "portuguese_audio.mp3",
    language="pt"
)
print(transcript.text)

# With custom prompt for specialized content
transcript = transcriber.transcribe(
    "medical_consultation.mp3",
    prompt="This is a medical consultation. Focus on medical terminology and patient symptoms."
)
print(transcript.text)
```

> **Note**: Esperanto's Google STT provider uses Gemini API's audio transcription capabilities, not Cloud Speech-to-Text API v2 (Chirp 3). This provides simpler authentication (API key only) and consistent integration with other Google GenAI features. Supported formats: MP3, WAV, AIFF, AAC, OGG, FLAC.

### Async Batch Processing

```python
transcriber = AIFactory.create_speech_to_text(
    "openai", "whisper-1",
    config={"timeout": 600.0}  # 10 minutes for large files
)

audio_files = [
    "episode_01.mp3",
    "episode_02.mp3",
    "episode_03.mp3"
]

async def transcribe_all():
    tasks = [
        transcriber.atranscribe(file)
        for file in audio_files
    ]
    return await asyncio.gather(*tasks)

transcripts = await transcribe_all()
for i, transcript in enumerate(transcripts, 1):
    print(f"\n=== Episode {i} ===")
    print(transcript.text[:200], "...")
```

### Detailed Transcription with Timestamps

```python
transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")

result = transcriber.transcribe("interview.mp3")

print(f"Language detected: {result.language}")
print(f"Duration: {result.duration:.2f} seconds")
print("\nSegments:")

for segment in result.segments:
    start = segment.start
    end = segment.end
    text = segment.text
    print(f"[{start:.2f}s - {end:.2f}s] {text}")
```

### Error Handling

```python
from esperanto.factory import AIFactory

transcriber = AIFactory.create_speech_to_text("openai", "whisper-1")

try:
    transcript = transcriber.transcribe("audio.mp3")
    print(transcript.text)
except FileNotFoundError:
    print("Audio file not found")
except Exception as e:
    print(f"Transcription error: {e}")
```

When the provider answers with a 4xx or 5xx, the error has the status in
[`status_code`](../configuration.md#http-status-of-an-api-error).

## Best Practices

### File Size Limits

Most providers have file size limits (typically 25MB). For larger files:

```python
# Option 1: Split audio file before transcription
# Use ffmpeg or similar tool to split into chunks

# Option 2: Use streaming if supported by provider

# Option 3: Compress audio file
# ffmpeg -i input.wav -ar 16000 -ac 1 output.mp3
```

### Audio Quality Recommendations

- **Sample rate**: 16kHz minimum for speech
- **Format**: MP3 or M4A for good compression
- **Mono vs Stereo**: Mono sufficient for speech, saves bandwidth
- **Bitrate**: 64-128 kbps adequate for voice

### Accuracy Tips

1. **Clear audio**: Reduce background noise before transcription
2. **Specify language**: Better accuracy than auto-detection
3. **Use prompts**: Provide context for technical terms or names
4. **Choose right model**: Larger models (e.g., whisper-large) for difficult audio

### Performance Considerations

- **Timeout**: Allow 1-2 minutes per minute of audio minimum
- **Async processing**: Use `atranscribe()` for multiple files
- **Local deployment**: OpenAI-Compatible with faster-whisper for best speed

## Advanced Topics

- **Timeout Configuration**: [docs/advanced/timeout-configuration.md](../advanced/timeout-configuration.md)
- **Resource Management**: [docs/advanced/connection-resource-management.md](../advanced/connection-resource-management.md)

## See Also

- [Provider Setup Guides](../providers/README.md)
- [Text-to-Speech](./text-to-speech.md)
- [Language Models](./llm.md)
