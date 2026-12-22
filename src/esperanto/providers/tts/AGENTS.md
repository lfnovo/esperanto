# Text-to-Speech Providers

Text-to-speech (TTS) provider implementations for generating audio from text.

## Files

- **`base.py`**: Abstract base class `TextToSpeechModel` defining the interface
- **`openai.py`**: OpenAI TTS (`openai`). `OpenAILegacyTextToSpeechModel` holds the shared `/audio/speech` request code (voices: alloy, echo, fable, nova, onyx, shimmer), also inherited by `openrouter.py` and `openai_compatible.py`; `OpenAITextToSpeechModel` routes by model: names containing `realtime` go through `OpenAIRealtimeSpeechMixin`, every other model goes through `/audio/speech` with the 2027-01-06 retirement `FutureWarning`
- **`openai_realtime.py`**: `OpenAIRealtimeSpeechMixin` and `is_realtime_model`, one Realtime WebSocket session per call; `websockets` is a base dependency, MP3 is encoded with `lameenc` from the optional `mp3` extra
- **`elevenlabs.py`**: ElevenLabs TTS with multilingual support
- **`google.py`**: Gemini TTS (`generateContent` with audio output), including multi-speaker speech
- **`vertex.py`**: Google Cloud Text-to-Speech REST API with Vertex credentials
- **`azure.py`**: Azure OpenAI TTS (deployment-based REST, classic and v1 GA API)
- **`openai_compatible.py`**: Generic OpenAI-compatible TTS API
- **`minimax.py`**: MiniMax native T2A v2 API (`/v1/t2a_v2`, hex-encoded audio)
- **`xai.py`**: xAI TTS API
- **`mistral.py`**: Mistral TTS API
- **`deepgram.py`**: Deepgram TTS API
- **`openrouter.py`**: OpenRouter TTS API

## Patterns

### Base Class Contract

All providers inherit from `TextToSpeechModel` (base.py) and must:

1. **Implement abstract methods**:
   - `generate_speech()`: Synchronous speech generation
   - `agenerate_speech()`: Async speech generation
   - `_get_models()`: Return list of available models (used by the deprecated
     `.models` property, which warns and points to `AIFactory.get_provider_models()`)
   - `available_voices` property: Return dict of available voices
   - `provider` property: Return provider name string

2. **Override `__post_init__()`**:
   - Call `super().__post_init__()` first
   - Set `api_key` from parameter or environment variable
   - Set `base_url` (if applicable)
   - Call `self._create_http_clients()` last

3. **Return standardized response**:
   - Use `AudioResponse` from `esperanto.common_types.tts`
   - Contains `audio_data` (bytes), `content_type` (MIME type), and optional
     `duration`, `voice`, `model`, `usage`, `provider` and `metadata`

### Voice Management

Each provider must implement `available_voices` property (base.py):

- Returns `Dict[str, Voice]` mapping voice ID → Voice object
- `Voice` contains: `id`, `name`, `language_code`, `gender`, optional `description`
- Used for voice discovery and validation

Example:

```python
@property
def available_voices(self) -> Dict[str, Voice]:
    return {
        "alloy": Voice(id="alloy", name="Alloy", language_code="en", gender="neutral"),
        "echo": Voice(id="echo", name="Echo", language_code="en", gender="male"),
        # ...
    }
```

### SSML Support

Base class defines `COMMON_SSML_TAGS` (base.py):

- Standard SSML tags: speak, break, emphasis, prosody, say-as, voice, audio, p, s, phoneme, sub
- Providers can override `get_supported_tags()` to return their specific tags
- Not all providers support SSML - check docs

No provider currently sends SSML as SSML: every implementation passes the text
as plain text (Vertex sends `input.text`, not `input.ssml`). ElevenLabs
interprets some tags inside the text; OpenAI and Google (Gemini) do not.

### Parameter Validation

Base class provides `validate_parameters()` (base.py):

- Checks text is non-empty string
- Checks voice is non-empty string
- Checks model is string (if provided)
- Call before making API request

```python
def generate_speech(self, text: str, voice: str, output_file: Optional[Union[str, Path]] = None, **kwargs):
    self.validate_parameters(text, voice)
    # Proceed with generation...
```

### File Saving

Base class provides `save_audio()` helper (base.py):

- Saves audio bytes to file
- Creates parent directories if needed
- Returns absolute path to saved file
- Raises IOError if saving fails
- The saved path is returned by `save_audio()`, not stored in `AudioResponse`

Use in implementations:

```python
audio_data = api_response.content

if output_file:
    file_path = self.save_audio(audio_data, output_file)
else:
    file_path = None

return AudioResponse(audio_data=audio_data, content_type="audio/mp3")
```

### HTTP Client Pattern

Same as other providers:

```python
def __post_init__(self):
    super().__post_init__()
    self.api_key = self.api_key or os.getenv("PROVIDER_API_KEY")
    self.base_url = self.base_url or "https://api.provider.com/v1"
    self._create_http_clients()
```

### Response Construction

Build `AudioResponse` from API results:

```python
from esperanto.common_types.tts import AudioResponse

return AudioResponse(
    audio_data=audio_bytes,
    content_type="audio/mp3",  # or "audio/wav", "audio/ogg", etc.
    voice=voice,
    model=self.model_name,
    duration=duration,  # if available
)
```

## Integration

- Imported by `factory.py` via `AIFactory._provider_modules["text_to_speech"]`
- Uses `AudioResponse`, `Voice` from `esperanto.common_types.tts`
- Inherits `HttpConnectionMixin` from `esperanto.utils.connect` (which combines `TimeoutMixin` and `SSLMixin`)

## Gotchas

- **Voice validation**: Check voice exists in `available_voices` before using
- **Audio format**: Different providers support different formats (MP3, WAV, OGG, etc.)
- **File extension**: Ensure output_file has correct extension for audio format
- **Text length limits**: APIs have character limits (OpenAI: 4096 chars, ElevenLabs: varies by plan)
- **Streaming support**: Some providers support streaming audio (OpenAI, ElevenLabs) - handle separately
- **Voice IDs vs names**: Some providers use IDs (google voice IDs), others use names
- **Language codes**: Different providers use different formats (Google uses BCP-47)
- **Speed/pitch/volume**: Providers expose these differently - map to common parameters or kwargs
- **SSML validation**: If provider doesn't support SSML, strip tags or raise error
- **Audio quality**: Providers offer different quality settings (bitrate, sample rate)
- **Billing**: TTS is billed per character - be mindful of costs
- **Deprecation warnings**: Use `_get_models()` internally (not the deprecated `.models` property)
- **Model name**: TTS has no `get_model_name()`; read `self.model_name` (set from the argument, the config or the provider default)

## When Adding a New Provider

Follow the [add-a-provider checklist in CONTRIBUTING.md](../../../../CONTRIBUTING.md#checklist) for registration, model discovery, exports, tests and docs. What is specific to text-to-speech providers:

- Inherit from `TextToSpeechModel` (`esperanto.providers.tts.base`) and return `AudioResponse` / `Voice` from `esperanto.common_types.tts`
- Define `available_voices` with the provider's voice catalog
- Call `validate_parameters()` before the request and write files with `save_audio()`

## Special Cases

### Google (Gemini)

- Calls the Gemini API `models/{model}:generateContent` endpoint over httpx with
  `responseModalities: ["AUDIO"]` and a prebuilt voice in `speechConfig`
- Authentication: `GOOGLE_API_KEY` or `GEMINI_API_KEY` (or `config["api_key"]`);
  no GCP credentials
- Fixed catalog of Gemini prebuilt voices in `available_voices`
- Returns `audio/wav`: raw PCM from the API is wrapped in a WAV container;
  a response that is already WAV is passed through
- `generate_multi_speaker_speech()` / `agenerate_multi_speaker_speech()` are a
  Google-only extension

### ElevenLabs

- High-quality voices with emotional range
- Supports voice cloning (custom voices)
- SSML support for some tags
- Different pricing tiers with different features
- Streaming support for long-form content
- Multilingual voices (single voice, multiple languages)

### OpenAI

- OpenAI retires the `/audio/speech` models on 2027-01-06: the `openai` provider warns on every `/audio/speech` call (not for Realtime models); the factory requires a model for it, the direct constructor keeps `tts-1` (#365)
- To reuse the `/audio/speech` request code, subclass `OpenAILegacyTextToSpeechModel` (what `openrouter.py` and `openai_compatible.py` do); it has no retirement warning and no Realtime routing
- Realtime models (`openai`): no hard-coded voice list (`available_voices` is empty, the name goes to OpenAI, see #356); output mp3 (`lameenc`, `mp3` extra) / wav / pcm; `speed` (0.25-1.5) maps to `session.audio.output.speed`, `instructions` is appended to the verbatim-reading instructions; other kwargs raise `ValueError`
- Six preset voices: alloy, echo, fable, nova, onyx, shimmer
- Two models: tts-1 (fast), tts-1-hd (high quality)
- No SSML support (plain text only)
- Supports speed adjustment (0.25-4.0x)
- Returns MP3 or other formats based on request

### Azure

- Azure OpenAI TTS deployments via REST `/audio/speech` (OpenAI voices), not the
  native Azure Speech Service
- Authentication: `api-key` header from `AZURE_OPENAI_API_KEY_TTS` /
  `AZURE_OPENAI_API_KEY` or `config["api_key"]`
- Classic URL: `{azure_endpoint}/openai/deployments/{deployment}/audio/speech?api-version={api_version}`;
  `api_version` is required
- **v1 GA API**: when `azure_endpoint` ends in `/openai/v1` (inferred, no config
  flag) the URL is `{azure_endpoint}/audio/speech`, the deployment goes in the
  `model` field (always sent there), and `api_version` is optional (appended as
  `?api-version=` only when set). See `docs/providers/azure.md`

### Vertex AI

- Calls the Cloud Text-to-Speech REST API (`texttospeech.googleapis.com/v1`)
  over httpx, authenticated through `VertexAuthMixin` (service account, ADC or
  the `gcloud` fallback)
- Requires a project: `vertex_project`, `VERTEX_PROJECT` or `GOOGLE_CLOUD_PROJECT`

### MiniMax

- Native `/v1/t2a_v2` endpoint (not OpenAI-compatible); audio comes back as a hex string inside JSON
- Shares `MINIMAX_API_KEY` / `MINIMAX_BASE_URL` with the language profile; a trailing `/v1` on the base URL is normalized away
- Keys are region-specific: international `api.minimax.io`, mainland China `api.minimax.cn` (legacy `api.minimaxi.com` still responds)
- API errors can arrive as HTTP 200 with a non-zero `base_resp.status_code`; `_response_json()` checks both
- Voice discovery via `POST /v1/get_voice` (system, cloned, generated voices); gender is not exposed, so voices are `NEUTRAL`
- Flat kwargs (`speed`, `volume`, `pitch`, `emotion`, `sample_rate`, `bitrate`, `channels`) map to MiniMax's nested `voice_setting` / `audio_setting`
- Streaming and non-hex `output_format` raise `ValueError` (not exposed through `generate_speech()`)

## Common Implementation Patterns

### Generating Speech

```python
def generate_speech(
    self,
    text: str,
    voice: str,
    output_file: Optional[Union[str, Path]] = None,
    **kwargs
) -> AudioResponse:
    self.validate_parameters(text, voice)

    # Build request payload
    payload = {
        "model": self.model_name,
        "voice": voice,
        "input": text,
    }
    payload.update(kwargs)  # Add provider-specific params

    # Make API request
    response = self.client.post(
        f"{self.base_url}/audio/speech",
        json=payload,
        headers=self._get_headers()
    )
    response.raise_for_status()

    audio_data = response.content

    # Save to file if requested
    file_path = None
    if output_file:
        file_path = self.save_audio(audio_data, output_file)

    return AudioResponse(
        audio_data=audio_data,
        content_type="audio/mp3",
        voice=voice,
        model=self.model_name,
    )
```

### Handling SSML

```python
def generate_speech(self, text: str, voice: str, output_file: Optional[Union[str, Path]] = None, **kwargs):
    # Check if text contains SSML
    is_ssml = text.strip().startswith("<speak>")

    if is_ssml:
        if not self._supports_ssml():
            # Option 1: Strip SSML tags
            import re
            text = re.sub(r'<[^>]+>', '', text)
            # Option 2: Raise error
            # raise ValueError("This provider does not support SSML")

    # Proceed with generation...
```

### Voice Discovery

```python
@property
def available_voices(self) -> Dict[str, Voice]:
    # For API providers with dynamic voice lists, cache this
    if not hasattr(self, "_voices_cache"):
        response = self.client.get(f"{self.base_url}/voices")
        response.raise_for_status()
        voices_data = response.json()

        self._voices_cache = {
            v["voice_id"]: Voice(
                id=v["voice_id"],
                name=v["name"],
                language_code=v.get("language", "en"),
                gender=v.get("gender", "neutral")
            )
            for v in voices_data
        }

    return self._voices_cache
```

### Async Implementation

```python
async def agenerate_speech(
    self,
    text: str,
    voice: str,
    output_file: Optional[Union[str, Path]] = None,
    **kwargs
) -> AudioResponse:
    self.validate_parameters(text, voice)

    payload = {
        "model": self.model_name,
        "voice": voice,
        "input": text,
    }
    payload.update(kwargs)

    response = await self.async_client.post(
        f"{self.base_url}/audio/speech",
        json=payload,
        headers=self._get_headers()
    )
    response.raise_for_status()

    audio_data = response.content

    file_path = None
    if output_file:
        file_path = self.save_audio(audio_data, output_file)

    return AudioResponse(
        audio_data=audio_data,
        content_type="audio/mp3",
        voice=voice,
        model=self.model_name,
    )
```
