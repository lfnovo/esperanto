# Deepgram

## Overview

Deepgram provides high-quality speech-to-text via its Nova and Whisper model families, and text-to-speech via its Aura model family. Aura-2 supports English, Spanish, French, German, Italian, Japanese, and Dutch voices; legacy Aura-1 voices are also available for English.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ❌ | Not available |
| Embeddings | ❌ | Not available |
| Reranking | ❌ | Not available |
| Speech-to-Text | ✅ | Nova-3 (default), Nova-2, and Whisper models (`whisper-large` through `whisper-tiny`) |
| Text-to-Speech | ✅ | Aura-2 and Aura-1 voice families |

**Official Documentation:** https://developers.deepgram.com/docs/tts-overview (TTS) and https://developers.deepgram.com/docs/listen-overview (STT)

## Prerequisites

### Account Requirements
- Deepgram account (sign up at https://deepgram.com)
- API key with STT and/or TTS access (the same `DEEPGRAM_API_KEY` is used for both)

### Getting API Keys
1. Visit https://console.deepgram.com
2. Navigate to "API Keys"
3. Create a new key or copy an existing one

## Environment Variables

```bash
# Deepgram API key (required)
DEEPGRAM_API_KEY="your-api-key"
```

## Quick Start

### Via Factory (Recommended)

```python
from esperanto.factory import AIFactory

# Text-to-speech
model = AIFactory.create_text_to_speech("deepgram", "aura-2-thalia-en")
response = model.generate_speech(
    text="Hello from Deepgram!",
    voice="aura-2-thalia-en",
)
with open("output.mp3", "wb") as f:
    f.write(response.audio_data)

# Speech-to-text
transcriber = AIFactory.create_speech_to_text("deepgram", "nova-3")
result = transcriber.transcribe("audio.mp3")
print(result.text)
```

### Direct Instantiation

```python
from esperanto.providers.tts.deepgram import DeepgramTextToSpeechModel
from esperanto.providers.stt.deepgram import DeepgramSpeechToTextModel

model = DeepgramTextToSpeechModel(
    api_key="your-api-key",
    model_name="aura-2-thalia-en",
)

transcriber = DeepgramSpeechToTextModel(
    api_key="your-api-key",
    model_name="nova-3",
)
result = transcriber.transcribe("audio.mp3")
```

## Speech-to-Text

Deepgram provides speech-to-text via its Nova and Whisper model families.

**Available Models:**

| Model | Description |
|-------|-------------|
| `nova-3` | Default; latest Nova model |
| `nova-2` | Previous-generation Nova model |
| `whisper-large` | Whisper large |
| `whisper-medium` | Whisper medium |
| `whisper-small` | Whisper small |
| `whisper-base` | Whisper base |
| `whisper-tiny` | Whisper tiny |

```python
from esperanto.factory import AIFactory

transcriber = AIFactory.create_speech_to_text("deepgram", "nova-3")
response = transcriber.transcribe(
    "audio.mp3",
    language="en",  # optional; omit for Deepgram language detection
)
print(response.text)
print(response.duration)  # audio duration in seconds, when provided
```

`transcribe` accepts a file path (`str`) or a file-like object (`BinaryIO`);
for file-like objects the content type is derived from the `name` attribute
when present. The response includes utterance-level `segments` when
Deepgram returns them, with per-utterance `channel`, `confidence`, `id`,
and `speaker` fields in `segment.metadata`. Note that the `language`
parameter is forwarded to Deepgram, while `prompt` is accepted by the
common interface but not forwarded by this provider.

Async:

```python
import asyncio
from esperanto.factory import AIFactory

async def transcribe_async():
    transcriber = AIFactory.create_speech_to_text("deepgram", "nova-3")
    response = await transcriber.atranscribe("audio.mp3")
    print(response.text)

asyncio.run(transcribe_async())
```

## Async Usage (Text-to-Speech)

```python
import asyncio
from esperanto.factory import AIFactory

async def main():
    model = AIFactory.create_text_to_speech("deepgram", "aura-2-thalia-en")
    response = await model.agenerate_speech(
        text="Hello from Deepgram async!",
        voice="aura-2-thalia-en",
    )
    with open("output.mp3", "wb") as f:
        f.write(response.audio_data)

asyncio.run(main())
```

## Text-to-Speech Parameters

The following keyword arguments to `generate_speech` / `agenerate_speech` are forwarded as Deepgram query parameters (other keyword arguments are ignored):

| Parameter | Type | Description |
|-----------|------|-------------|
| `encoding` | str | Output encoding: `mp3` (default), `wav`, `flac`, `ogg`, `aac`, `opus`, `linear16` |
| `container` | str | File format container: `mp3`, `wav`, `ogg`, `none` |
| `sample_rate` | int | Sample rate in Hz: `8000`, `16000`, `22050`, `24000`, `48000` |
| `bit_rate` | int | Bitrate in bits/sec (e.g. `128000`) |
| `speed` | float | Speaking rate multiplier, range 0.7–1.5 (default 1.0) |

Example with extra parameters:

```python
response = model.generate_speech(
    text="Slow and clear.",
    voice="aura-2-thalia-en",
    encoding="wav",
    sample_rate=16000,
    speed=0.85,
)
```

## Input Limit

Deepgram TTS accepts up to **2000 characters** per request. Split longer texts into chunks if needed.

## Available Voices

Voices are available as the `DEEPGRAM_VOICES` constant in `esperanto.providers.tts.deepgram`, and also via the `available_voices` property on the model instance.

### Aura-2 English (41 voices)

| Voice ID | Name | Gender |
|----------|------|--------|
| aura-2-thalia-en | Thalia | Female |
| aura-2-andromeda-en | Andromeda | Female |
| aura-2-helena-en | Helena | Female |
| aura-2-apollo-en | Apollo | Male |
| aura-2-arcas-en | Arcas | Male |
| aura-2-aries-en | Aries | Male |
| aura-2-amalthea-en | Amalthea | Female |
| aura-2-asteria-en | Asteria | Female |
| aura-2-athena-en | Athena | Female |
| aura-2-atlas-en | Atlas | Male |
| aura-2-aurora-en | Aurora | Female |
| aura-2-callista-en | Callista | Female |
| aura-2-cora-en | Cora | Female |
| aura-2-cordelia-en | Cordelia | Female |
| aura-2-delia-en | Delia | Female |
| aura-2-draco-en | Draco | Male |
| aura-2-electra-en | Electra | Female |
| aura-2-harmonia-en | Harmonia | Female |
| aura-2-hera-en | Hera | Female |
| aura-2-hermes-en | Hermes | Male |
| aura-2-hyperion-en | Hyperion | Male |
| aura-2-iris-en | Iris | Female |
| aura-2-janus-en | Janus | Male |
| aura-2-juno-en | Juno | Female |
| aura-2-jupiter-en | Jupiter | Male |
| aura-2-luna-en | Luna | Female |
| aura-2-mars-en | Mars | Male |
| aura-2-minerva-en | Minerva | Female |
| aura-2-neptune-en | Neptune | Male |
| aura-2-odysseus-en | Odysseus | Male |
| aura-2-ophelia-en | Ophelia | Female |
| aura-2-orion-en | Orion | Male |
| aura-2-orpheus-en | Orpheus | Male |
| aura-2-pandora-en | Pandora | Female |
| aura-2-phoebe-en | Phoebe | Female |
| aura-2-pluto-en | Pluto | Male |
| aura-2-saturn-en | Saturn | Male |
| aura-2-selene-en | Selene | Female |
| aura-2-theia-en | Theia | Female |
| aura-2-vesta-en | Vesta | Female |
| aura-2-zeus-en | Zeus | Male |

### Aura-2 Other Languages

- **Spanish** (`-es`): celeste, estrella, nestor, sirio, carina, alvaro, diana, aquila, selena, javier, agustina, antonia, gloria, luciano, olivia, silvia, valerio
- **French** (`-fr`): agathe, hector
- **German** (`-de`): julius, viktoria, elara, aurelia, lara, fabian, kara
- **Italian** (`-it`): livia, dionisio, melia, elio, flavio, maia, cinzia, cesare, perseo, demetra
- **Japanese** (`-ja`): fujin, izanami, uzume, ebisu, ama
- **Dutch** (`-nl`): rhea, sander, beatrix, daphne, cornelia, hestia, lars, roman, leda

### Aura-1 English (Legacy)

`aura-asteria-en`, `aura-luna-en`, `aura-stella-en`, `aura-athena-en`, `aura-hera-en`, `aura-orion-en`, `aura-arcas-en`, `aura-perseus-en`, `aura-angus-en`, `aura-orpheus-en`, `aura-helios-en`, `aura-zeus-en`

## See Also

- [Speech-to-Text Guide](../capabilities/speech-to-text.md)
- [Text-to-Speech Guide](../capabilities/text-to-speech.md)
- [OpenAI Provider](./openai.md)
- [ElevenLabs Provider](./elevenlabs.md)
