# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

**Versioning.** We announce deprecations in a minor release with a
`DeprecationWarning` naming the replacement. Removals belong under
**Removed** in a major release. Behaviour changes that require callers to
adapt belong under **Changed** with a **Breaking** label in a major release,
after a minor release with migration guidance.

## [Unreleased]

### Fixed

- A response that starts with `<think>` and ends before `</think>`, for example
  at the token limit, no longer returns its reasoning as the answer.
  `Message.cleaned_content` is now `""` and `Message.thinking` holds the
  reasoning. JSON and schema modes raise `EmptyCompletionError` for it: JSON mode
  returned the reasoning, and schema mode raised `StructuredOutputValidationError`.
  (#561)
- `to_langchain()` now sets `stream_usage=True` on the built-in `xai` and
  `minimax` profiles so `.stream()` and `.astream()` return `usage_metadata`.
  Other OpenAI-compatible profiles and custom `openai-compatible` endpoints
  still default off; opt in with `supports_stream_usage=True` on
  `OpenAICompatibleProfile` or `langchain_model.stream_usage = True`. (#554)

## [2.30.0] - 2026-12-29

### Added

- Python 3.14 is supported and tested, with every extra. (#563)

### Changed

- **Python 3.11 is now the minimum.** Python 3.10 reached end of life in October
  2026. On 3.10, pip and uv keep installing 2.29.0; to get newer releases,
  upgrade Python. (#563)

### Fixed

- `to_langchain()` on Anthropic, Google, Vertex AI and Mistral language models
  now forwards `streaming=True` when `config={"streaming": True}` is set,
  matching OpenAI and the other OpenAI-compatible adapters. (#555)
- `pip install esperanto` on Python 3.14 or newer installs the current release.
  `requires-python` had an upper limit, so pip silently chose 0.1.2, from 2024.
  (#563)
- Vertex AI language, embedding and text-to-speech providers now send
  `x-goog-user-project` from a nonempty `GOOGLE_CLOUD_QUOTA_PROJECT` when
  authenticating through the `gcloud` CLI fallback (no `google-auth` credentials
  object). When credentials are loaded, `x-goog-user-project` still comes only
  from `credentials.quota_project_id`. (#548)

## [2.29.0] - 2026-12-28

### Changed

- **xAI language models default to `grok-4.5`, and OpenRouter's to
  `openai/gpt-5.4-mini`.** The old defaults, `grok-2-latest` and
  `anthropic/claude-2`, are no longer served, so a call that named no model
  failed with a 404. Calls that name a model do not change.
- **OpenAI language models default to `gpt-5.4-mini`.** OpenAI shuts down the
  old default, `gpt-4o-mini`, on 2027-01-14. If you name no model, answers will
  differ, tokens cost more, and `temperature` and `top_p` are dropped with a
  warning, as on every GPT-5 model. To choose for yourself, name a model. (#536)
- **Google language and speech-to-text models default to
  `gemini-3.5-flash-lite`.** Google shut down the old default,
  `gemini-2.5-flash`, on 2026-12-01 and already answers it with
  `gemini-3.5-flash-lite`, so the model that answers does not change. The name in
  `response.model` does. The speech-to-text model list names current models. (#527)
- **Vertex language models default to `gemini-3.8-flash` in the `global`
  location.** Google retired the old default, `gemini-2.5-flash`, and
  answered "not found" for its replacement in the old default location,
  `us-central1`. Requests with no location now go to `global`, also when you
  name a model, and you cannot control which region processes them. If that
  matters, set `vertex_location` or `VERTEX_LOCATION`. If you already set a
  location but no model, check that it serves `gemini-3.8-flash`, or name a
  model that it does serve. Embeddings still default to `us-central1`. (#520)
- **`to_langchain()` for Google and Vertex requires
  `langchain-google-genai>=4.3.0`.** The adapters set `api_version`, a field
  that 4.2.x silently ignores, which would send requests to the wrong path.
  Upgrade with `pip install "langchain-google-genai>=4.3.0,<5.0.0"`. (#374)
- Jina embedding: `base_url` is now a prefix, as in every other provider. It
  defaults to `https://api.jina.ai/v1` and `/embeddings` is appended. See
  Deprecated for URLs that already end in `/embeddings`; any other full
  endpoint URL needs to become a prefix. (#374)
- **Claude 4.x warns when it drops `top_p`.** Claude 4.x and older models
  reject `temperature` and `top_p` together, so Esperanto sends `temperature`
  only. Dropping a `top_p` other than Esperanto's default (`0.9`) now emits a
  `UserWarning` naming it, in `chat_complete()`, `achat_complete()` and
  `to_langchain()`, instead of a debug log (or nothing, in `to_langchain()`),
  as D-003 requires. `ARCHITECTURE.md` now states the D-003 rule and links to
  it. (#472)
- **Claude 5+ warns when it drops `top_p`.** A `top_p` other than Esperanto's
  default (`0.9`) is now named in the `UserWarning` even when a temperature is
  set. The request itself does not change. (#482)
- **`websockets` is now a base dependency.** OpenAI's Realtime API is served
  over a WebSocket and is the only way to reach OpenAI text-to-speech after
  2027-01-06, so `pip install esperanto` now installs `websockets>=15.0`
  alongside `pydantic` and `httpx`. Decision D-025 supersedes D-015. (#365)
- **The `openai` TTS provider warns about OpenAI's retirement.** OpenAI retires
  every model served by `/audio/speech` (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`)
  on 2027-01-06. Every call that goes to `/audio/speech` now emits a
  `FutureWarning` that names the date and a Realtime model to use with the same
  provider. Models passed by name are sent as before; once OpenAI turns one off,
  OpenAI's own error is surfaced. Realtime models, OpenRouter and
  OpenAI-compatible TTS emit no warning. To silence it while you migrate, use
  `warnings.filterwarnings("ignore", message="OpenAI retires", category=FutureWarning)`.
  (#365)
- **`AIFactory.create_text_to_speech("openai")` needs a model.** Without one it
  now raises a `ValueError` asking for a model, before any request, instead of
  OpenAI's raw 400. `OpenAITextToSpeechModel()` created directly with no model
  still uses `tts-1`. (#365)
- **OpenAI `/audio/speech` code moved to `OpenAILegacyTextToSpeechModel`.**
  `OpenAITextToSpeechModel`, `OpenRouterTextToSpeechModel` and
  `OpenAICompatibleTextToSpeechModel` all inherit from it.
  `OpenRouterTextToSpeechModel` and `OpenAICompatibleTextToSpeechModel` are no
  longer subclasses of `OpenAITextToSpeechModel`, so
  `isinstance(x, OpenAITextToSpeechModel)` is now false for them; their calls
  behave as before. Code that uses that check to find services speaking
  OpenAI's `/audio/speech` format can check `OpenAILegacyTextToSpeechModel`
  instead. (#365)
- Catching `EsperantoError` now covers both `ToolCallValidationError` and
  `StructuredOutputValidationError`. Both are importable from `esperanto`. (#386)
- Importing Esperanto no longer configures logging. The `esperanto` logger
  gets only a `NullHandler`, so its records follow the application's logging
  setup instead of going to stdout at INFO. To see them, configure logging,
  for example `logging.basicConfig(level=logging.INFO)`, or call
  `esperanto.utils.logging.setup_logging()` for the old output. (#378)
- `import esperanto` no longer imports torch, transformers and
  sentence-transformers. `TransformersRerankerModel` is loaded on first use. (#378)
- The Transformers embedding and reranker providers pass their cache
  directory to the model loaders instead of setting `TRANSFORMERS_CACHE` for
  the whole process. The embedding provider now also reads
  `config={"model_cache_dir": ...}`. (#378)
- Providers create their HTTP clients on first use instead of at
  construction, so sync-only code never opens an async client. Code that
  patched `httpx.Client` / `httpx.AsyncClient` only around construction no
  longer captures them; assign `model.client` / `model.async_client` instead.
  (#379)
- `aclose()` and `async with model:` now close both clients that were
  created. `close()` and `with model:` close the sync client and emit a
  `ResourceWarning` if an async client is still open; use `await
  model.aclose()` or `async with` to close it. (#379)
- Explicit `close()` and `aclose()` now raise cleanup errors instead of
  silently ignoring them; garbage-collection cleanup still suppresses them.
  To keep the old behaviour, wrap the call in `contextlib.suppress(Exception)`.
  (#379)
- On the providers that pass HTTP clients to LangChain (OpenAI, Azure
  OpenAI, Groq, OpenRouter, Perplexity and OpenAI-compatible endpoints),
  repeated `to_langchain()` calls on the same model reuse one HTTP client
  pair instead of creating a new one each time. Closing the Esperanto model
  does not close that pair. (#379)
- Every text-to-speech provider now checks `text` and `voice` before sending a
  request and raises `ValueError` when either is not a non-empty string, in
  `generate_speech`, `agenerate_speech` and the multi-speaker methods (every
  speaker's voice). Before, only MiniMax and OpenAI's Realtime models did;
  Mistral raised `RuntimeError` and the others sent the request and surfaced
  the API's error. Code that catches `RuntimeError` for empty text should catch
  `ValueError`. Deepgram and OpenRouter use their default voice only when
  `voice` is omitted or `None`; an empty `voice` used to select it too. (#387)
- Mistral: a failed model listing is logged as a warning instead of printed to
  stdout. (#387)
- **Embeddings warn about options the provider does not support.** Turning on
  `late_chunking` or `truncate_at_max_length` with a provider other than Jina or
  Transformers now emits a `UserWarning` naming the provider and the option, in
  `embed()` and `aembed()`. In `config` they were dropped without notice. Remove
  the option to silence it; 3.0 will raise an error. (#492)
- **OpenAI reasoning models warn when they drop `temperature` or `top_p`.** On
  `o1`, `o3`, `o4`, `gpt-5` and GPT-6 models, a value other than Esperanto's
  default (`1.0` and `0.9`) now emits a `UserWarning` naming it, on the OpenAI,
  Azure and OpenAI-compatible providers, in native calls and in
  `to_langchain()`. OpenRouter warns in native calls that use these names
  without the `openai/` prefix. OpenRouter and Azure also warn when LangChain
  itself removes the `temperature` passed on by `to_langchain()`, as it does for
  `gpt-5`. The request itself does not change. (#489)
- **Claude 4.x warns when it changes `temperature`.** Claude 4.x and older
  models accept `0.0` to `1.0`, so Esperanto sends `1.5` as `1.0` and `-0.5` as
  `0.0`. It now emits a `UserWarning` with the original and the sent value, in
  `chat_complete()`, `achat_complete()` and `to_langchain()`. The request itself
  does not change. (#501)

### Added

- **Embedding batch ceiling in OpenAI-compatible profiles.** Set
  `max_embed_batch_size` in `OpenAICompatibleProfile(...)` when an endpoint
  accepts fewer than 2048 texts per request. `embed_batch_size` can lower that
  ceiling, not raise it. (#414)
- **Segments and duration for the OpenAI-compatible STT provider.** Whisper-named
  models now request `response_format=verbose_json`, so `TranscriptionResponse`
  carries `segments`, `duration` and the detected `language` from servers such as
  Speaches, LocalAI and whisper.cpp. Other models get `json` (segments stay
  `None`), and `config["response_format"]` overrides the choice: set it to `json`
  if your server rejects `verbose_json`. (#324)
- **Realtime models under the `openai` TTS provider.**
  `AIFactory.create_text_to_speech("openai", "gpt-realtime-2.1-mini")` generates
  speech with OpenAI's Realtime API, OpenAI's recommended replacement for the
  `/audio/speech` models, through the same `generate_speech` /
  `agenerate_speech` interface and `AudioResponse`. The model decides the
  endpoint: model names containing `realtime` go through one Realtime session per
  call, which asks the model to read the text word for word; other models keep
  using `/audio/speech`. `response_format` (mp3, wav, pcm), `speed` (0.25 to
  1.5) and `instructions` are mapped onto the session; other `/audio/speech`
  parameters raise a `ValueError`. Esperanto keeps no list of Realtime voices:
  the voice name is sent as given. MP3 output needs the new optional `mp3` extra
  (`pip install "esperanto[mp3]"`, which installs `lameenc`); WAV and PCM work
  with the base install. (#365)
- **Eden AI built-in profile.** Eden AI is now available as an
  OpenAI-compatible profile serving language and embedding, via
  `AIFactory.create_language("edenai", "gpt-5.5")` and
  `AIFactory.create_embedding("edenai", "mistral-embed")` with `EDENAI_API_KEY`.
  Two endpoints share the same API surface and the same key, the default
  `https://api.edenai.run/v3` and `https://api.eu.edenai.run/v3`; set
  `EDENAI_BASE_URL` to switch. Discovery covers both declared modalities:
  language models come from `/v3/models` and embedding models from
  `/v3/embeddings/models`, so
  `AIFactory.get_provider_models("edenai", model_type="embedding")` reaches the
  embedding catalog. Neither listing requires a key. Closes #264.
- **Azure OpenAI v1 GA API support.** The Azure LLM, embedding, speech-to-text
  and text-to-speech providers now use Azure's v1 API when the endpoint ends in
  `/openai/v1` (for example `AZURE_OPENAI_ENDPOINT=https://<res>.openai.azure.com/openai/v1`),
  with no new config flag. In v1 mode the URL is `{endpoint}/{path}` without
  `api-version`, the deployment name is sent as `model`, and `api_version` is
  optional (appended as `?api-version=` only when set). Classic endpoints are
  unchanged and still require `api_version`; the error message now points to
  the `/openai/v1` alternative. (#262)
- **Provider reranker scores.** Cohere, Jina and Voyage rerankers accept
  `config={"normalize_scores": False}` to return `relevance_score` as sent by
  the provider. A document keeps its score regardless of `top_k` or the other
  documents in the call, so thresholds can be tuned per provider and model.
  (#377)
- **Speech-to-text segments on Mistral and OpenRouter.** Mistral calls now
  request segment timestamps, and Whisper models on OpenRouter request
  `verbose_json`, so `segments` is filled. On OpenRouter, `language` is then the
  one the provider detected (for example `english`), as with OpenAI. Mistral
  models before Voxtral Transcribe 3 do not accept timestamps together with
  `language`, so passing `language` to them still returns `segments=None`.
  Mistral responses now report the `language` you passed when the API returns
  none. (#324)

### Fixed

- **`.stream()` and `.astream()` stream on models from `to_langchain()`.** On
  OpenAI, Azure OpenAI, Groq, OpenRouter, Perplexity and every OpenAI-compatible
  provider, they returned the whole answer in one chunk unless the model was
  created with `config={"streaming": True}`. `invoke()` changes only inside
  `astream_events()`, where it now streams too. To keep one chunk, set
  `disable_streaming = True` on the converted model. Streams from OpenAI and Azure
  OpenAI include `usage_metadata`. Some other endpoints, such as xAI and MiniMax,
  send it only on request: set `stream_usage = True` on the converted model. (#550)
- **GPT-6 on the OpenAI and OpenAI-compatible providers.** Models named `gpt-6`,
  `gpt-6-*` or `gpt-6.*` are handled as reasoning models: `temperature` and
  `top_p` are omitted and `max_tokens` is sent as `max_completion_tokens`, in
  native calls and in `to_langchain()`. System messages keep their role. (#323)
- MiniMax model discovery reports the 1M-token context window of `MiniMax-M4`,
  `MiniMax-M4-Highspeed` and `MiniMax-M3.1-Flash`, whatever the casing of the
  model ID. (#347)
- Vertex chat, embedding and Cloud Text-to-Speech now forward the quota
  project configured on Google credentials in sync and async requests.
  This fixes local user ADC calls to Cloud TTS that require a quota project.
  The caller needs the `serviceusage.services.use` permission on that project,
  now for chat and embedding too. (#442)
- **A stream cut before its final event raises instead of ending as a success.**
  If the connection closed cleanly mid-answer, the iterator just stopped, and
  the caller took a partial answer for a complete one; with Ollama's thinking
  models, the joined content also kept an open `<think>` block. Every provider
  now raises `RuntimeError` after the chunks received, unless every choice got
  its `finish_reason`. On SSE streams, `[DONE]` also counts as the end, because
  compatible servers and gateways do not all send both. (#529)
- **Multi-turn tool calling on Gemini 3 and later, on Google and Vertex.** The
  thought signature of a function call was dropped, and Google rejects the next
  request without it. It is now in the new `ToolCall.metadata` and goes back
  when you send `message.tool_calls` in the history. If you rebuild the calls by
  hand, copy `metadata` too; without it, the request carries the value Google
  documents to skip the check. (#522)
- Gemini through an OpenAI-compatible endpoint also keeps the thought signature and
  sends it back, when the model name contains `gemini`. (#532)
- OpenAI-compatible streaming: tool calls that the endpoint sends without `index`, as
  Gemini's does, are now numbered in the order they arrive. Code that joins chunks by
  `index` merged parallel calls into one. The last chunk of a Gemini stream with tool
  calls has `finish_reason="tool_calls"`, as in the other providers. (#532)
- Vertex: parallel tool calls no longer fail when their results are sent back. Each
  result went in its own message, and Vertex requires them together. (#522)
- Google and Vertex: results of parallel tool calls are sent in the order of the
  calls. Two calls to the same function could get each other's result when the
  results were in another order. (#522)
- Google and Vertex streaming: tool calls that arrive in separate chunks have
  different `index` values. All of them could have the same one, so code that joins
  chunks by `index` merged the calls. (#522)
- **Static model lists name current models.** Anthropic adds Claude Opus 5.6,
  Sonnet 5.6 and Haiku 5.5 and drops `claude-sonnet-4-5-20250929`, retired on
  2026-11-30. The Vertex list, and the list Google falls back to when the API
  does not answer, replace the retired Gemini 2.5 and 1.x models with
  `gemini-3.8-flash` and `gemini-3.5-flash-lite`. (#458)
- **Forced tool choice on Claude Opus 5.6 and Sonnet 5.6.** Both reject it, so
  `tool_choice="required"` or a specific tool now falls back to `"auto"` with a
  `UserWarning` instead of failing with a 400. (#458)
- **`stream=True` streams on every LLM provider.** Every provider except Azure
  sent streaming requests with `client.post()`, which reads the whole body
  before returning, so all chunks arrived in one burst after the model had
  finished. Chunks now reach the caller as the server sends them, and closing
  the iterator closes the HTTP response. Vertex now calls
  `:streamGenerateContent` instead of returning the whole answer as one chunk.
  The request is still sent before `chat_complete()` returns, and an HTTP error
  raises there with the same `RuntimeError` message as a non-streaming call;
  only the body is read as it arrives, so keep the model open until you finish
  iterating: a stream read after its `with` block now fails. (#370)
- **Streaming no longer drops events split across network reads.** The SSE
  parser was copied into each provider and split each read on newlines, so an
  event that straddled two reads was silently skipped. One shared line-buffered
  parser replaces the copies. (#370)
- **Azure streaming errors raise `RuntimeError`.** A non-2xx status on a
  streaming request raised `httpx.ResponseNotRead` instead of
  `RuntimeError: Azure OpenAI API error: ...`. The error now raises from
  `chat_complete()` / `achat_complete()`, like every other provider, instead of
  on the first iteration. (#370)
- **An error in the middle of a stream raises `RuntimeError`.** When a provider
  reported a failure after the first chunks, the stream ended as if the answer
  were complete, or raised an unrelated error such as `KeyError`, depending on
  the provider. The chunks before the failure still arrive, then the iterator
  raises with the provider's message. A stream that ends without any event also
  raises, instead of looking like an empty answer. (#370)
- **Streaming chunks share one id.** Anthropic, Cohere, Google, Vertex and
  Ollama gave every chunk a new id; all chunks of a stream now carry the same
  one (Anthropic's and Cohere's message id, Gemini's `responseId` when sent),
  as OpenAI-dialect providers already did. (#370)
- `from esperanto.providers.tts import *` no longer raises `AttributeError`. (#387)
- `to_langchain()` on OpenAI, Azure OpenAI, Groq, OpenRouter, Perplexity and
  OpenAI-compatible models no longer hides a `TypeError` or `AttributeError`
  raised while creating the HTTP clients. Before, LangChain silently used its
  own clients, without the configured timeout and SSL settings. (#387)
- OpenAI-compatible speech-to-text sends `.mp4` and `.m4a` files as `audio/mp4`
  on every host, like the other providers. (#387)
- Jina, Voyage and Mistral: API errors keep the reason the provider gave. A JSON
  body without `error.message`, such as Jina's and Voyage's `{"detail": "..."}`
  or Mistral's top-level `message`, was reported as `Unknown error` or a bare
  `HTTP 400`. An `error` that is not an object, such as `{"error": "boom"}`,
  raised an `AttributeError` in the Jina models and the Voyage reranker. The
  response body is now shown in both cases, when `error.message` is empty, and
  in Mistral's model listing.
- `base_url` is no longer silently ignored by ten providers: Google (LLM,
  embedding, STT, TTS), Vertex (LLM, embedding, TTS), Groq LLM, Mistral
  embedding and Azure STT. Each resolves the argument or `config` value first,
  then its existing environment variable, then its default, as the other
  providers do. For Google, `base_url` is the full prefix including the version
  (e.g. `https://proxy.example/v1beta`), while `GEMINI_API_BASE_URL` keeps
  meaning a host with `/v1beta` appended. For Vertex, `base_url` replaces the
  regional host and version; the `projects/.../locations/...` path is still built
  from the configured project and location. Azure STT accepts `base_url` as the
  endpoint, as Azure LLM, embedding and TTS already did. `to_langchain()` for
  Groq, Google and Vertex now sends requests to the same URL as the native
  calls when a custom `base_url` is set. (#374)
- Groq `to_langchain()` always sends requests to the model's own endpoint, the
  default included. `GROQ_API_BASE`, which the native calls never read, no
  longer redirects only the converted model. To use another endpoint, set
  `base_url`. (#374)
- Google `to_langchain()` does the same: `GOOGLE_GEMINI_BASE_URL`, which the
  native calls never read, no longer redirects only the converted model. (#374)
- Speech-to-text: a segment returned with a null `start` or `end` no longer fails
  the whole transcription with a `TypeError`. The text is returned, `segments` is
  `None` and a warning says so. (#324)
- OpenRouter speech-to-text: `prompt` is now sent. It was accepted and silently
  dropped. (#510)
- Speech-to-text: `config["response_format"]` set to `text`, `srt`, `vtt` or `lrc`
  now raises a `ValueError` before the request. The call used to fail after the
  audio was sent, because the response is not JSON. The OpenAI-compatible provider
  used to ignore the option. (#425)
- Jina and Transformers embeddings now honor `late_chunking` and
  `truncate_at_max_length` given in the call, as in
  `embed(texts, late_chunking=True)`. They were ignored without notice. The call
  wins over `config`, in `embed()` and `aembed()`. (#492)
- Anthropic: on Claude 4.x and older, `to_langchain()` now clamps `temperature`
  to 0-1, like `chat_complete()` and `achat_complete()`. (#498)
- OpenAI, OpenAI-compatible, Azure reasoning models, Groq, and Perplexity now
  send an explicit `max_tokens=850` (passed to the constructor, via `config`,
  assigned after creation, or passed per call) instead of treating it as the
  inherited default and dropping it. An omitted default stays omitted, including
  across `dataclasses.replace()`. (#490)
- Azure: `to_langchain()` now works with v1 GA endpoints (ending in
  `/openai/v1`). It returns a `ChatOpenAI` pointed at the endpoint with the
  deployment as `model`, needs no `api_version`, and sends a configured one as
  the `api-version` query parameter. Classic endpoints still return
  `AzureChatOpenAI`, unchanged. (#413)
- Mistral: Magistral models return `message.content` as a list of `thinking`
  and `text` chunks. Esperanto stored the Python repr of that list in
  `content`, which broke `cleaned_content` and schema-mode structured output.
  The `text` chunks are now joined into `content` for complete responses and
  streaming deltas, sync and async; `thinking` chunks are left out of
  `content` (#470).
- `AIFactory.get_provider_models("google")` now follows every page of Google's
  model list instead of returning only the first 50 entries. The deprecated
  `.models` property had the same problem and now asks Google, Cohere and
  Anthropic for up to 1000 models. For a Google language model it now lists only
  models that support `generateContent`, like `get_provider_models()`, and for a
  Google embedding model only those that support `embedContent`.
- Speech-to-text: `transcribe()` and `atranscribe()` accept file objects without
  a usable name, such as `tempfile.TemporaryFile()` or the `.file` of a FastAPI
  `UploadFile`. They raised a `TypeError`, or uploaded the audio without a file
  name. They now get the same default as `io.BytesIO`: the file name `audio.mp3`,
  or an MP3 content type or format for Deepgram, Google and OpenRouter, which
  receive no file name.
- Google and Vertex AI: thought summaries (parts marked `"thought": true`) no
  longer leak into `Message.content`. `content` and `cleaned_content` now hold
  only the answer, schema-mode structured output parses it, and a streamed
  chunk that carries only thoughts emits no text. This applies to complete and
  streamed responses, sync and async. Responses without thought parts are
  unchanged. (#471)
- Anthropic: Claude 5 and newer models (`claude-sonnet-5`, the default, and
  every later Sonnet, Opus, Haiku, Fable and Mythos model) reject `temperature`
  and `top_p`. Esperanto no longer sends either parameter to these models, in
  `chat_complete()`, `achat_complete()` and `to_langchain()`, and emits a
  `UserWarning` naming the dropped value instead of failing with a 400. The
  implicit `temperature=1.0` is dropped silently. Claude 4.x and older models
  are unchanged. (#459)
- Anthropic: the static model list used for offline fallback and
  `AIFactory.get_provider_models("anthropic")` now includes Claude Fable 5.2
  (`claude-fable-5-2`) with its 1M-token context window.
- Anthropic: Claude Fable 5.2 (`claude-fable-5-2`) and Claude Mythos 5.2
  (`claude-mythos-5-2`) reject forced tool choice like Fable 5.1 and Mythos 5.1.
  `tool_choice="required"` or a specific tool now falls back to `"auto"` with a
  `UserWarning` instead of failing with a 400. (#369)
- OpenAI-compatible `to_langchain()` now forwards the instance `extra_body`
  to `ChatOpenAI(extra_body=...)`, with the same reserved keys stripped as the
  native calls, so fields such as `chat_template_kwargs` reach vLLM and
  similar servers through LangChain. (#333)
- **Embedding `task_type` and `output_dimensions` (#385).** Several providers
  silently dropped these settings although their APIs support them.
  `output_dimensions` now reaches OpenAI, Azure, OpenRouter, OpenAI-compatible,
  Ollama, Voyage, Mistral, Google and Vertex. `task_type` now reaches Voyage,
  Cohere and Vertex. If you already set `output_dimensions` for one of these
  providers, new vectors will have that size, so re-embed stored vectors or
  remove the setting. An unknown `task_type`, or an unknown Cohere
  `input_type`, now raises `ValueError`.
- Google and Vertex share Gemini mapping, omit unset sampling options, reject
  unsupported roles and match tool results by call ID. Safety stops report
  `content_filter`. Blocked prompts raise `RuntimeError` with the reason.
  Both providers and Anthropic preserve all system instructions. (#383, #384)
- Vertex async calls share one credential refresh without blocking the event
  loop or tying up a worker per caller. Embeddings recheck credentials per batch.
  When ADC cannot load `GOOGLE_APPLICATION_CREDENTIALS`, construction now raises
  instead of silently switching identities. Correct the credentials file or
  unset the variable to use the default credential search. (#395)
- **Transformers reranking (#376).** A failed scorer could return fabricated
  scores of `0.5`. This data correctness fix ships in 2.x because callers
  cannot distinguish a failed ranking from a genuine tie. Scoring failures
  and malformed rankings now raise `RuntimeError`. Catch it around `rerank`
  or `arerank` if you want to keep the original retrieval order on failure.
  Generic sequence classifiers use CrossEncoder, and Mixedbread v2 scores
  are matched to the original document indices.
- Ollama now reports `length` for truncated responses that previously defaulted
  to `stop` without tool calls. A tool call anywhere in the stream takes
  precedence. Async requests now validate messages like sync requests. (#381)
- Transformers embeddings now average only the chunks belonging to each input.
  [Re-embed affected collections](docs/providers/transformers.md#late-chunking)
  built with `late_chunking=True` and multiple texts per call. (#380)
- Assistant history accepts returned `ToolCall` objects directly across LLM
  providers and omits stream-only indices when replaying calls. (#396)
- Structured output now skips leading `<think>...</think>` blocks when parsing
  JSON schema responses and detecting empty answers, including Ollama responses
  with a separate `thinking` field. (#381)
- All providers: API errors show the reason for any response format. Most
  providers read a single JSON shape and reported any other as a bare
  `HTTP 400`. Now the message field is shown when there is exactly one;
  otherwise the response body is, up to 1,000 characters, which also limits HTML
  error pages. OpenRouter chat and Groq speech-to-text errors no longer say
  `OpenAI API error`. Azure chat streaming also shows the reason; it used to
  raise `httpx.ResponseNotRead`. (#504)
- Model discovery: a failed listing shows the reason for any response format,
  as API calls do. Most listings reported an unexpected JSON body as a bare
  `HTTP 403`, and Ollama's never showed the reason. (#504)
- Azure deployments named `gpt-6`, `gpt-6-*`, or `gpt-6.*` now omit sampling
  parameters and use `max_completion_tokens` for explicit token limits. (#411)
- Azure `o1`, `o3`, `o4` and `gpt-5` deployments now pass the model's token
  limit to LangChain as `max_completion_tokens`, so `to_langchain()` no longer
  triggers LangChain's `model_kwargs` warning. A `max_tokens` or
  `max_completion_tokens` passed to `to_langchain()` now overrides the model's
  limit, even when it is `850`. (#447)
- ElevenLabs sync and async transcription now send `language` as `language_code`
  and return the provider's language code unchanged, falling back to the hint
  if the response omits the code. (#397)
- Model discovery: `AIFactory.get_provider_models()` now lists the models of every
  OpenAI-compatible profile, built in (`dashscope`, `novita`, `zai`, `ppq`,
  `omlx`) or registered by the user, with the profile's key, URL, prefix filter
  and `owned_by`. `omlx` works without a key. A registered profile wins over a
  provider of the same name, and a `model_type` that neither supports raises
  `ProviderCapabilityError`. `ppq` lists chat, embedding and speech models, each
  with its type. For the other profiles and `openai-compatible`, `model_type` now
  hides a model only when its ID clearly names another type, so names like
  `glm-5.2`, `bge-m3` or `multilingual-e5-large-instruct` are kept.
  `get_provider_models("openai-compatible", model_type=...)` used to ignore the
  type and now applies it. A malformed listing raises `RuntimeError`. (#493)
- `Choice` and `StreamChoice` now preserve a null `finish_reason` as `None`.
  This prevents callers from mistaking the string `"None"` for an early
  end to a stream. (#371)
- OpenAI, OpenAI-compatible, Azure, Jina, Mistral, OpenRouter and Voyage now
  restore embedding order from response indices and reject batches with
  invalid indices or a different number of vectors than inputs. (#406)
- Anthropic honors disabled tool use and parallel restrictions. Cohere now
  requires the selected function and rejects missing or unknown names. (#382)
- Embedding providers keep HTTP client settings and Azure endpoint options
  out of request bodies. (#373)
- `create_speech_to_text` and `create_text_to_speech` accept every config key,
  including SSL settings, `response_format` and the Azure options, and no longer
  modify the caller's dictionary. TTS providers read `config=` when constructed
  directly, Google and Vertex TTS honor `base_url`, Vertex TTS honors
  `vertex_project`, and Azure speech-to-text honors `api_key`. OpenAI-compatible
  speech-to-text and embedding clients use the configured `timeout`; embedding
  now defaults to the documented 120 seconds. `timeout: None` means "not given"
  on every provider. (#372)
- Config keys no longer invoke properties or overwrite provider methods or
  private state. (#375)
- OpenAI-compatible discovery isolates catalogs by credential. Editing a returned
  model list no longer changes subsequent discovery results. (#407)
- Transformers late chunking no longer downloads and loads `all-MiniLM-L6-v2`
  next to the requested model, or encodes every sentence of long texts with it.
  The result was never used, so chunks and vectors stay the same and nothing
  needs re-embedding. (#453)
- Transformers late chunking now gives the same chunks whether or not
  `sentence-transformers` and `scikit-learn` are installed. Without them, the
  token limit was applied as characters and texts were split into much smaller
  chunks. If your install lacked either package,
  [re-embed long texts](docs/providers/transformers.md#late-chunking) built with
  `late_chunking=True`; `esperanto[transformers]` installs have both and are
  unaffected. The missing packages warning now appears only when
  `output_dimensions` is set. (#500)
- Speech-to-text uploads send only the file's base name instead of its full
  local path, on OpenAI, Groq, Azure, Mistral, ElevenLabs and OpenAI-compatible.
  A path or file object whose name has no extension, such as
  `tempfile.NamedTemporaryFile()`, is now treated as MP3 on every provider, like
  one without a name; Google used to raise `ValueError`. (#503)
- Vertex AI language and embedding models use the endpoint Google documents for
  the location: `global` works instead of returning 404, and `us` and `eu` use
  the multi-region hosts. An empty `VERTEX_LOCATION` counts as not set. (#502)
- Vertex embedding honours `vertex_project` and `vertex_location` in `config`, as
  the language model does. Through the factory both were ignored, so requests
  could go to another project or region than the one configured. (#502)
- Vertex `to_langchain()` always sends requests to the same URL as the native
  calls. It now uses `v1` instead of the SDK's `v1beta1`, and
  `GOOGLE_VERTEX_BASE_URL`, which the native calls never read, no longer
  redirects only the converted model. To use another endpoint, set `base_url`.
  (#502)
- Ollama streams the reasoning of a thinking model as one `<think>` block.
  Every piece used to arrive in `delta.content` inside its own
  `<think></think>`, so the joined text had hundreds of blocks. It now equals
  the content of the same response without streaming. `delta.thinking` keeps the
  spaces of each piece, so the pieces can be joined. (#524)
- Anthropic non-streaming `chat_complete()` and `achat_complete()` now include
  tokens written to and read from the prompt cache in `usage.prompt_tokens`
  and `usage.total_tokens`. No configuration changes are needed.
- Google and Vertex language models now include `thoughtsTokenCount` in
  `usage.completion_tokens` (treating missing or `null` counts as `0`), so
  reported completion token counts go up for thinking models. Responses without
  `thoughtsTokenCount` keep their existing counts. (#540)
- Text-to-speech: `voice=None` now uses the default voice on `openai` (including
  Realtime), `azure`, `xai`, `minimax` and `openai-compatible`, sync and async, as
  `deepgram` and `openrouter` already did. It raised `ValueError`. Providers that
  require `voice` (`elevenlabs`, `google`, `mistral`, `vertex`) still raise. (#518)

### Deprecated

- Cohere, Jina and Voyage rerankers warn when `normalize_scores` is omitted.
  Set `config={"normalize_scores": True}` to keep the current per-call
  scaling or `config={"normalize_scores": False}` to use provider scores.
  The default stays unchanged in 2.x. The switch to provider scores is
  planned for 3.0. (#377)
- Jina embedding warns when `base_url` is the full endpoint, ending in
  `/embeddings`. It keeps working in 2.x; pass the prefix instead, such as
  `https://api.jina.ai/v1`. (#374)

Field deprecation warnings require Pydantic 2.7 or later.
The following APIs are targeted for removal in 3.0. See the
[migration guide](docs/migrating-to-3.0.md) for replacements and prerequisites.

- `LanguageModel`, `EmbeddingModel` and `RerankerModel` warn when passed the
  ignored private constructor argument `_config=`. Use `config={"timeout": 30}`
  to pass options before `_config=` is removed in 3.0. (#375)
- Use `create_language`, `create_speech_to_text` and `create_text_to_speech`
  in place of `AIFactory.create_llm`, `create_stt` and `create_tts`.
- Reading `Message.function_call` now warns. Use `Message.tool_calls`.
- Replace provider `.models` with `AIFactory.get_provider_models` where supported.
- Pass `api_key` and `base_url` to `create_text_to_speech` through `config`.
- Replace `OpenAICompatibleProfile(default_model=...)` with `default_models`.
- Replace `DeepSeekLanguageModel` and `XAILanguageModel` with `AIFactory.create_language`.
- `LanguageModel.clean_config()` warns. Read the model's attributes directly. (#387)
- `AVAILABLE_VOICES` on the OpenAI, OpenAI-compatible, OpenRouter, Azure and xAI
  text-to-speech classes warns. Use the `available_voices` property. (#387)
- `TextToSpeechModel.get_supported_tags()` and `COMMON_SSML_TAGS` warn. They have
  no replacement: Esperanto never read them. (#387)

### Removed

- **CI: `claude.yml` workflow** removed. The workflow that answered `@claude`
  mentions in issues and PRs is deleted, and reviews on fork PRs no longer
  queue a `Claude Code` run for approval. `cubic-dev-ai` covers automated PR
  review since #138. (#452)

### Documentation

- **Provider matrices match the factory registry.** The matrices in `README.md`
  and `docs/providers/README.md` listed Mistral, xAI, Deepgram, Google and
  OpenRouter capabilities as missing and left out some providers. Novita and
  oMLX now have their own pages, every provider page is linked, and
  `.env.example` and the configuration guide cover the providers they lacked.
  (#391)
- **Examples match the API.** Embedding, speech-to-text and text-to-speech
  examples now use the values the methods return (`List[List[float]]`,
  `TranscriptionResponse`, `AudioResponse`), and direct instantiation examples
  import the `stt` and `tts` classes that exist. Subtitle output (`srt`, `vtt`)
  and `together` model discovery are no longer documented, since neither works.
  LLM defaults and timeout validation are corrected too. (#390)
- **Speech speed and format are shown where they work.** The text-to-speech
  examples now pass `speed` and `response_format` to `generate_speech()`;
  OpenAI, Azure and OpenAI-compatible providers ignore them in `config`. The
  Jina page no longer shows `to_langchain()` on embeddings, which does not
  exist. (#393)
- **Shorter contributor guides.** `AGENTS.md`, `ARCHITECTURE.md` and
  `CONTRIBUTING.md` are rewritten to match the code and the active decisions,
  and replace the guides that were under `src/`. `REVIEW.md` says what blocks a
  merge, and `decisions/INDEX.md` lists the decisions. (#392, #393)

## [2.28.0] - 2026-10-03

### Added

- **Z.ai provider.** New built-in OpenAI-compatible profile (`zai`) for Z.ai's
  GLM models, defaulting to `glm-5.2`. Configure with `ZAI_API_KEY`; override the
  endpoint with `ZAI_BASE_URL`. (#234)
- **`EmptyCompletionError` for empty structured responses.** When `structured`
  is set (`json` or `json_schema`) and a choice comes back with empty content
  and no tool calls, every LLM provider now raises
  `EmptyCompletionError(EsperantoError)` instead of returning an empty string.
  The error carries `model` and `finish_reason`, and its message suggests
  raising `max_tokens` when the budget ran out. This mainly affects Claude
  Opus 5.5, whose thinking can consume the whole `max_tokens` budget. Plain
  chat (no `structured`) is unchanged. Streaming is not checked. (#292)

### Changed

- **Anthropic model lists include the current generation.** The offline
  fallback list and `AIFactory.get_provider_models("anthropic")` now include
  `claude-opus-5-5`, `claude-sonnet-5-5` and `claude-fable-5-1`. Context windows
  now match Anthropic's Models API: `claude-opus-5`, `claude-sonnet-5` and
  `claude-sonnet-4-5-20250929` report 1M tokens instead of 200K. When the live
  `/models` call succeeds, `context_window` now comes from `max_input_tokens`
  instead of `max_tokens` (the output cap). Both lists now share one
  definition. The default model is unchanged (`claude-sonnet-5`).
- **Anthropic finish reasons use the shared vocabulary.** `stop_reason:
  "max_tokens"` is now reported as `finish_reason="length"`, and `"refusal"` as
  `"content_filter"`, matching the other providers. This applies to streaming
  and non-streaming responses. Code that compared Anthropic's `finish_reason`
  to `"max_tokens"` or `"refusal"` must use the new values. (#292)
- **Anthropic warns on `structured={"type": "json"}`.** Anthropic cannot
  enforce a generic JSON mode, so the output is prompt-guided only.
  `chat_complete()`, `achat_complete()` and `to_langchain()` now emit a
  `UserWarning` recommending `{"type": "json_schema", "schema": ...}`. Request
  behavior is unchanged. (#292)

- **The `transformers` extra accepts transformers 5 and sentence-transformers 6.**
  The extra previously capped `transformers<5` and `sentence-transformers<6`,
  which kept installs on transformers 4.57, a version with published security
  advisories fixed only in 5.x. The caps are now `<6` and `<7`; local embedding
  and reranking were verified on transformers 5.18 and sentence-transformers
  6.1. The transformers reranker now passes `dtype` instead of the deprecated
  `torch_dtype`. The development lockfile is refreshed to current releases.
  (#312)

### Documentation

- **OpenRouter page refreshed.** Model ids checked against OpenRouter's live
  model list (several, including every `anthropic/claude-3*` id, no longer
  exist). The page now documents the OpenRouter embedding provider, which it
  wrongly listed as unavailable. Speech and transcription model lists, the
  LangChain example (`ConversationChain` no longer exists in LangChain 1.x) and
  model discovery via `AIFactory.get_provider_models("openrouter")` are
  updated. The provider matrix now marks OpenRouter embeddings, STT and TTS as
  supported. (#299)
- **LangChain and async streaming examples work again.** The LangChain guide
  is rewritten for LangChain 1.x (LCEL chains, message-list memory,
  `create_agent`, retrieval with an Esperanto embeddings adapter, streaming,
  async); 18 of its 24 examples failed before, from removed LangChain APIs
  and `create_language(..., api_key=...)`, which the factory does not accept.
  The README and 12 provider pages replace `ConversationChain` with
  `invoke()`. Async streaming examples now `await achat_complete(...)` before
  iterating. (#302)

### Fixed

- **Anthropic `to_langchain()` no longer warns with `json_schema` on
  langchain-anthropic 1.7+.** langchain-anthropic 1.7 declares `output_config`
  as a field and warns when it arrives through `model_kwargs`, so every
  conversion with `structured={"type": "json_schema", ...}` emitted a
  `UserWarning`. Esperanto now passes `output_config` directly when
  `ChatAnthropic` declares it, and keeps `model_kwargs` for older versions. The
  schema reached the request either way. (#311)
- **Perplexity works again without an explicit model.** The default
  Perplexity model, `llama-3-sonar-large-32k-online`, is rejected by
  Perplexity as invalid, so `create_language("perplexity", None)` failed. The default
  is now `sonar`. `get_provider_models("perplexity")` listed only retired
  `llama-3.1-sonar-*` models and the provider's own list included the
  deprecated `sonar-reasoning` and the invalid `r1-1776`; both now share one
  list of current models (`sonar`, `sonar-pro`, `sonar-reasoning-pro`,
  `sonar-deep-research`) with context windows. Docs updated. (#309)
- **Groq works again without an explicit model.** The default Groq model,
  `mixtral-8x7b-32768`, was retired by Groq, so `create_language("groq", None)`
  failed. The default is now `openai/gpt-oss-120b`. Groq model discovery
  reports each model's real context window instead of a fixed 128K, and the
  Groq docs and examples use current models. (#304)
- **`to_langchain()` keeps the configured timeout on every provider.**
  Anthropic, Google, Vertex, Mistral, OpenRouter and Cohere dropped
  Esperanto's timeout when converting to LangChain, so converted models used
  the LangChain/SDK default instead. They now pass the resolved timeout
  (`config["timeout"]`, then `ESPERANTO_LLM_TIMEOUT`, then 60 seconds).
  Mistral's LangChain timeout is whole seconds, so fractional values round
  up. OpenRouter now also gives LangChain its own HTTP clients with
  Esperanto's SSL settings, as OpenAI does. (#305)
- **Forced tool choice no longer fails on Claude Opus 5.5, Sonnet 5.5, Fable
  5.1 and Mythos 5.1.** These models reject `tool_choice="required"` and a specific tool
  with a 400. Esperanto now sends `tool_choice="auto"` for them (keeping
  `parallel_tool_calls=False`) and emits a `UserWarning` saying the tool call is
  no longer guaranteed. Other models are unchanged. (#298)
- **Gemini 3.8 TTS audio no longer ends in a burst of noise.**
  `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts` return a complete WAV
  file, which Esperanto wrapped in a second WAV header, so players read the inner
  header as samples. Google TTS now passes WAV responses through unchanged and
  wraps only raw PCM, using the sample rate from the response mime type when
  present. Both 3.8 models are now listed. (#291)
- **Ollama timeout preserved in LangChain conversion.** `.to_langchain()` now
  passes the configured timeout to both sync and async `ChatOllama` clients,
  which previously waited indefinitely. Precedence is unchanged: `config["timeout"]`,
  then `ESPERANTO_LLM_TIMEOUT`, then 60 seconds. Slow local inference may need a
  higher timeout. (#290)

## [2.27.0] - 2026-09-05

### Added

- **MiniMax M3 and text-to-speech support.** MiniMax now defaults to
  `MiniMax-M3` with its 1M-token context window and supports native TTS through
  `/v1/t2a_v2`, including sync/async generation and account voice discovery.
  (#265)

- **SiliconFlow provider.** New built-in OpenAI-compatible profile (`siliconflow`)
  for SiliconFlow's hosted DeepSeek / Qwen / GLM / Kimi models, with static model
  discovery via `AIFactory.get_provider_models("siliconflow")`. Defaults to the
  global endpoint (`api.siliconflow.com`); set `SILICONFLOW_BASE_URL` for a
  mainland China (`api.siliconflow.cn`) account. (#235)

### Documentation

- **MiniMax Anthropic-compatible endpoint.** Documented how to route the native
  `anthropic` provider at MiniMax's Anthropic-protocol API via `base_url`, with
  the regional (international / mainland China) URLs. (#278)

### Fixed

- **Provider credentials are redacted from object representations.** API keys
  and configuration dictionaries no longer appear in dataclass `repr` output,
  preventing failed requests and test tracebacks from leaking credentials.

## [2.26.0] - 2026-07-29

### Added

- **Automatic embedding batching across all providers.** `embed()` / `aembed()`
  now transparently split large inputs into requests that respect each provider's
  per-request limit and concatenate the results in input order, so a list that
  worked on one provider no longer breaks after a provider swap (applies the
  Hot-Swap-First Defaults principle to embeddings). Ceilings: OpenAI / Azure /
  OpenAI-compatible / Jina 2048, Voyage 1000, Cohere / OpenRouter 96, Mistral 64,
  Google 250, Vertex 25 (conservative — `:predict` also caps at 20k tokens),
  Ollama unbatched; `transformers` keeps its own internal
  batching. Lower it per model with `config={"embed_batch_size": N}` (clamped to
  the provider maximum; `N <= 0` raises `ValueError`); `embed([])` makes zero API
  calls. Google and Vertex now use the native `:batchEmbedContents` /
  multi-instance `:predict` endpoints instead of one HTTP call per text — a large
  speedup for big inputs. (#108, #203)

### Fixed

- **Anthropic no longer defaults to a retired model.** Anthropic has withdrawn
  the entire `claude-3` family, and every Anthropic model hardcoded in Esperanto
  belonged to it — including the default, `claude-3-7-sonnet-20250219`, so
  `create_language("anthropic")` without an explicit `model_name` failed
  outright. The default is now `claude-sonnet-5`, and the provider's fallback
  list plus `get_provider_models("anthropic")` now carry the current family
  (`claude-opus-5`, `claude-sonnet-5`, `claude-opus-4-5-20251101`,
  `claude-sonnet-4-5-20250929`, `claude-haiku-4-5-20251001`). Docs updated.

  Note that `claude-sonnet-5` is an undated alias: it tracks Anthropic's current
  Sonnet 5 release rather than staying fixed. Pass a dated id
  (e.g. `claude-sonnet-4-5-20250929`) when you need the model pinned.
- **Schema-driven structured output works again on OpenAI and Anthropic.**
  `structured={"type": "json_schema", "schema": <PydanticModel>}` was rejected
  before the request ever ran: OpenAI's strict mode requires
  `additionalProperties: false` on every object, Anthropic's `output_config`
  requires the same, and Pydantic's `model_json_schema()` emits neither. The
  schema is now normalized — recursively, so nested models under `$defs` are
  covered too — on a copy, leaving a caller's own dict untouched. Verified live
  against OpenAI, Anthropic, Google, Groq, Mistral and Cohere.

  OpenAI's strict mode additionally requires *every* property to be listed in
  `required`, which a schema with optional fields cannot satisfy. Rather than
  fail the call or silently promote optional fields to required (which would
  change your schema's meaning), such a request is sent with `strict: false` and
  a debug log. The response is still validated against the schema locally, so
  nothing is weakened beyond the provider-side guarantee.

- **Google and Vertex no longer default to a retired model.** Google has
  withdrawn `gemini-2.0-flash` — it still appears in the models listing but any
  `generateContent` call returns "This model is no longer available", so
  `create_language("google")` without an explicit `model_name` failed outright.
  Both providers now default to `gemini-2.5-flash`, and the hardcoded fallback
  model lists drop the withdrawn `gemini-2.0-flash`, `gemini-1.5-pro`,
  `gemini-1.5-flash` and `gemini-pro` in favor of `gemini-2.5-flash` /
  `gemini-2.5-pro`. Docs updated to stop recommending the retired model.

  Note when upgrading: `gemini-2.5-flash` is a *thinking* model, and its
  reasoning tokens are drawn from the same budget as the answer. If you pass a
  tight `max_tokens` (roughly under a few hundred) you may now see truncated
  output where `gemini-2.0-flash` fit comfortably — raise the budget or pass an
  explicit `model_name`.

- **`to_langchain()` now forwards a custom base URL for Google.** Converting a
  Google (Gemini) model configured with a custom endpoint (`GEMINI_API_BASE_URL`)
  to LangChain previously reconnected to the official
  `generativelanguage.googleapis.com`. `ChatGoogleGenerativeAI` accepts a plain
  `base_url`, so the custom host is now forwarded (with the `/v1beta` suffix
  stripped). The default endpoint is still omitted so LangChain uses its own
  default. Completes the `to_langchain()` base URL audit started in #229. (#248)

- **Every non-Whisper OpenAI and Azure transcription model now works.** Both
  providers requested `response_format=verbose_json` for any model that didn't
  match a narrow `gpt-4o-*-transcribe` name shape (Azure hardcoded it outright),
  so `gpt-transcribe`, `gpt-4o-transcribe-diarize`, `gpt-live-transcribe` and
  every Azure `gpt-4o-*-transcribe` deployment failed before transcription
  started with `response_format 'verbose_json' is not compatible with model ...`.
  `verbose_json` is a Whisper-only capability, so the check is now an allowlist:
  Whisper models get `verbose_json`, anything unrecognized degrades to `json`
  (`segments` and `duration` stay `None`) instead of hard-failing — a new model
  no longer breaks on arrival. `config={"response_format": ...}` overrides the
  detection, which matters on Azure where the deployment name is user-chosen and
  may not reveal the underlying model. (#269, #263)

## [2.25.1] - 2026-07-19

### Fixed

- **Vertex AI now authenticates from a service-account key file across all
  modalities.** `VertexTextToSpeechModel` and `VertexEmbeddingModel` previously
  ignored a configured key and shelled out to the `gcloud` CLI (unusable in
  containers where `gcloud` isn't installed). All three Vertex providers now
  share one auth path (`VertexAuthMixin`): explicit key file (`credentials_file`
  or `credentials_path` config, or `GOOGLE_APPLICATION_CREDENTIALS`) →
  Application Default Credentials → `gcloud` CLI as a last resort. A missing
  `gcloud` binary now raises a clear error instead of an opaque crash. (#249)
- **`to_langchain()` now forwards a custom base URL for Anthropic and Cohere.**
  Previously, converting an Anthropic- or Cohere-compatible model (configured with
  a custom `base_url`) to LangChain silently reconnected to the official API.
  Anthropic strips the `/v1` suffix that `ChatAnthropic` doesn't expect. The
  default endpoint is still omitted so LangChain uses its own default. (#229)

### Changed

- **ElevenLabs default models bumped to the latest.** Speech-to-text now defaults
  to `scribe_v2` (was `scribe_v1`) and lists it in model discovery; text-to-speech
  now defaults to `eleven_v3` (was `eleven_multilingual_v2`). Both older models
  remain usable by passing an explicit `model_name`. Verified against the live
  ElevenLabs API. (#245)

## [2.25.0] - 2026-07-18

### Added

- **oMLX built-in profile + `requires_api_key` flag** — [oMLX](https://github.com/madroidmaq/omlx),
  a local OpenAI-compatible MLX server for Apple Silicon, is now a built-in
  profile (`omlx`, `capabilities={"language", "embedding"}`, base URL
  `http://localhost:11435/v1`, override via `OMLX_API_BASE`). A new
  `requires_api_key` flag on `OpenAICompatibleProfile` (default `True`) lets
  local/no-auth endpoints tolerate a missing API key — it falls back to
  `"not-required"` instead of raising. oMLX sets no default models (bring your
  own), so pass a `model_name`. (#228)

- **Multi-modality OpenAI-compatible profiles** — a registered
  `OpenAICompatibleProfile` can now serve `embedding`, `speech_to_text`, and
  `text_to_speech` in addition to `language`, via a new opt-in `capabilities`
  field (default: `{"language"}`) and per-modality `default_models`. The four
  factories (`create_language`/`create_embedding`/`create_speech_to_text`/
  `create_text_to_speech`) resolve profiles through one shared precedence chain
  (`ProfileAwareMixin`). Requesting a modality a profile doesn't declare raises
  the new typed `ProviderCapabilityError` (unless a first-class class of the same
  name covers it — e.g. xAI is a `language` profile and a first-class TTS class,
  which keeps working). A profile that declares a modality but sets no default
  model raises a clear error rather than falling back to a placeholder the
  endpoint has never heard of. New base exception `EsperantoError`
  (`ProviderCapabilityError` extends it), seeding the normalized exception
  hierarchy. (#230)
- **Schema-driven structured outputs across all LLM providers** — set
  `config={"structured": {"type": "json_schema", "schema": MyPydanticModel}}`
  (or a JSON Schema dict) and read the parsed, validated result from
  `response.structured`. Works consistently across OpenAI, Azure, OpenAI-compatible
  (incl. profile providers like DeepSeek/xAI/DashScope/MiniMax), Google (Gemini),
  Vertex AI, Anthropic (`output_config.format`), Groq, Mistral, Ollama, OpenRouter,
  Perplexity, and Cohere. The parsed object is the source of truth on each choice's
  message (`choices[i].message.structured`), surfaced at the top level via
  `response.structured` (mirrors `content`), so multi-choice (`n>1`) responses each
  carry their own parsed value. Schema mode is non-streaming in v1
  (`stream=True` raises `ValueError`); providers/models that can't honor a
  `json_schema` request fail fast with a clear error rather than silently degrading.
  (#95)
- **PayPerQ (PPQ) provider — LLM, embedding, STT, TTS** — PayPerQ is now
  selectable across all four modalities via `AIFactory.create_language`,
  `create_embedding`, `create_speech_to_text`, and `create_text_to_speech` with
  provider `"ppq"`. PPQ is a pay-as-you-go gateway exposing hundreds of models
  from many labs through a single OpenAI-compatible endpoint. Added as a built-in
  multi-modality `OpenAICompatibleProfile` (base URL `https://api.ppq.ai/v1`,
  `PPQ_API_KEY`, optional `PPQ_BASE_URL`) with per-modality defaults (`auto`,
  `openai/text-embedding-3-small`, `nova-3`, `deepgram_aura_2`), so it inherits
  streaming, tool calling, and JSON mode from the OpenAI-compatible
  implementation. Ships with profile unit tests and provider docs. (#238)
- **OpenRouter text-to-speech and speech-to-text** — OpenRouter is now
  selectable for TTS via `AIFactory.create_text_to_speech("openrouter", ...)`
  and for STT via `AIFactory.create_speech_to_text("openrouter", ...)`, using
  `OPENROUTER_API_KEY`. Rounds out OpenRouter to LLM + TTS + STT. (#224)
- **Novita AI language provider** — Novita is now selectable via
  `AIFactory.create_language("novita", "moonshotai/kimi-k2.5")` with
  `NOVITA_API_KEY`. Novita is a pay-as-you-go gateway to many open-source models
  through a single OpenAI-compatible endpoint, added as a built-in
  `OpenAICompatibleProfile` (base URL `https://api.novita.ai/openai`, optional
  `NOVITA_BASE_URL`). (#120)

### Deprecated

- **`OpenAICompatibleProfile(default_model=...)`** — use
  `default_models={"language": ...}` instead. The old field still works as a
  back-compat alias for the language default and now emits a `DeprecationWarning`.
  (#230)

## [2.24.0] - 2026-06-23

### Added

- **Deepgram speech-to-text provider** — Deepgram is now selectable for STT via
  `AIFactory.create_speech_to_text("deepgram", "nova-3")`, complementing the
  existing Deepgram TTS provider. Posts to `/v1/listen` with `utterances=true`,
  authenticates with the shared `DEEPGRAM_API_KEY`, and normalizes the response
  to a `TranscriptionResponse`: `text` always, plus `segments` (built from
  `results.utterances`, with Deepgram-specific extras — confidence, channel, id,
  speaker — under each segment's `metadata`). When Deepgram returns no utterance
  timing, `segments` stays `None` rather than being fabricated. Ships with
  mocked-API unit tests. (#202)

### Fixed

- **OpenAI STT `gpt-4o-transcribe` compatibility** — the OpenAI STT provider no
  longer hardcodes `response_format="verbose_json"`, which only `whisper-1`
  accepts. It now sends `verbose_json` for the Whisper family (preserving
  segments and duration) and `json` for the `gpt-4o-transcribe` /
  `gpt-4o-mini-transcribe` family, which previously failed with a compatibility
  error. When those models omit segments/duration, the corresponding
  `TranscriptionResponse` fields stay `None`. (#204)
- **`mypy --strict` re-exports** — the package-level `__all__` is now a static
  literal instead of a runtime-built list, so downstream packages compiling with
  `mypy --strict` (which implies `no_implicit_reexport`) can
  `from esperanto import AIFactory` without "does not explicitly export
  attribute" errors. Runtime import behavior, including graceful degradation for
  missing optional dependencies, is unchanged. (#190)

## [2.23.0] - 2026-06-16

### Added

- **Cohere provider (LLM, Embedding, Reranker)** — Cohere is now a first-class
  provider across three capabilities, integrated via its native v2 API
  (`/v2/chat`, `/v2/embed`, `/v2/rerank`) rather than an OpenAI-compatible
  profile, because its differentiators (`documents`-based RAG, citations,
  `input_type` embeddings, native tool format) are not exposed on the
  compatibility endpoint. Authentication is shared via `COHERE_API_KEY`.
  - **LLM** (`AIFactory.create_language("cohere", "command-a-03-2025")`):
    chat, streaming, and tool calling. Esperanto's `top_p` maps to Cohere's
    `p`. Cohere-specific RAG fields (`documents`, `citation_options`,
    `connectors`) pass through via `config` without changing the universal
    `chat_complete` surface; returned citations are not surfaced on
    `ChatCompletion` in this version (out of scope).
  - **Embedding** (`AIFactory.create_embedding("cohere", "embed-v4.0")`):
    `input_type`-aware (default `search_document`, configurable per-call), with
    automatic batching to Cohere's 96-texts-per-request limit.
  - **Reranker** (`AIFactory.create_reranker("cohere", "rerank-v4.0-pro")`):
    maps `top_k` to Cohere's `top_n`, returns a normalized `RerankResponse`.
  - **Model discovery**: `AIFactory.get_provider_models("cohere")` lists chat,
    embed, and rerank models live via `/v1/models`, tagged by Esperanto type.
  All three capabilities ship with mocked-API unit tests and documentation in
  `docs/providers/cohere.md`. (#110)

## [2.22.0] - 2026-05-22

### Added

- **STT segments + Whisper/Voxtral usage** — Speech-to-text responses now carry
  timestamped segments and STT-specific usage on `TranscriptionResponse`. Two
  new common types are exported from `esperanto.common_types`:
  - `TranscriptionSegment` (`text`, `start`, `end`, optional
    `metadata: Dict[str, Any]`) — the per-item metadata escape hatch holds
    provider-specific extras such as `avg_logprob`, `compression_ratio`,
    `no_speech_prob`, `confidence`, and `speaker`, so the top-level interface
    stays uniform across providers.
  - `TranscriptionUsage` (`input_seconds`, `input_tokens`, `output_tokens`,
    `total_tokens`) — STT-aware usage with `input_seconds` for audio billing,
    distinct from the LLM `Usage` type.
  `TranscriptionResponse` gains a `segments: Optional[List[TranscriptionSegment]]`
  field (defaults to `None`). For Whisper-family providers (OpenAI, Groq,
  Azure), Esperanto now automatically requests `response_format=verbose_json`
  in the underlying HTTP call so callers receive segments and `duration`
  without any extra configuration ("Hot-Swap-First Defaults"). Mistral
  natively returns segments and a `usage` block with `prompt_audio_seconds` —
  both are now mapped onto the response. ElevenLabs and Google leave
  `segments=None` (they don't return them and Esperanto never synthesizes
  segments from text alone, per the "Unsupported Response Fields Stay `None`"
  principle). Resolves #146 (Whisper-family segments + usage) and #193
  (Azure parity). (#146, #193)

### Changed

- **`TranscriptionResponse.usage` is now `Optional[TranscriptionUsage]`** (was
  `Optional[Usage]`, the LLM token-usage type). No existing STT provider in
  Esperanto populated `usage` before this release, so callers reading from
  STT responses are not affected in practice. New STT-specific fields
  (`input_seconds`) are only available on the new type.

## [2.21.0] - 2026-05-15

### Added

- **Deepgram TTS provider** — first-class `DeepgramTextToSpeechModel` for Deepgram's Aura model family. Supports the Aura-2 voice catalog across English, Spanish, French, German, Italian, Japanese, and Dutch, plus Aura-1 legacy English voices. Authenticates via `DEEPGRAM_API_KEY` (header form `Authorization: Token …`). Sync (`generate_speech`) and async (`agenerate_speech`) parity, encoding/container/sample_rate/bit_rate/speed query-param passthrough (with `container` driving the response `content_type` MIME), and a 2000-char input limit per request. Accessible via `AIFactory.create_text_to_speech("deepgram", "aura-2-thalia-en")`. (#50)
- **`extra_body` passthrough on `OpenAICompatibleLanguageModel`** — instance-level via `config={"extra_body": {...}}` (applied to every request) and per-call via the new keyword-only `extra_body=` argument on `chat_complete` / `achat_complete`. Per-call extras shallow-merge over instance-level (per-call wins on key collision). Esperanto stays neutral: no validation, no interpretation — the merged dict is injected into the top-level outgoing JSON payload as-is, so the upstream server (vLLM, LocalAI, etc.) sees `top_k`, `min_p`, `repetition_penalty`, `guided_json`, and any other server-specific extras directly. A small set of reserved keys is silently stripped from `extra_body` because they have first-class arguments and overriding them via `extra_body` would desync the wire request from Python-side state: `stream` (controls the response-parsing branch via the `stream=` argument) and `tools` / `tool_choice` / `parallel_tool_calls` (used by the tool-call validator against the resolved tool set). Scoped to the openai-compatible class only; first-class providers keep their explicit param surfaces. New `docs/providers/vllm.md` covers the typical vLLM recipe. (#70)
- **Real-API release tests for STT, TTS, and reranker** — `tests/integration/test_stt_real.py`, `tests/integration/test_tts_real.py`, and `tests/integration/test_reranker_real.py` cover all providers per type. Tests are gated with `@pytest.mark.release` and excluded from the default `uv run pytest` run; invoke with `uv run pytest -m release`. (#169)
- **Per-call `max_tokens`, `temperature`, `top_p` overrides** — `chat_complete()` and `achat_complete()` now accept `max_tokens`, `temperature`, and `top_p` keyword arguments that override the instance-level values for a single request. Supported by all LLM providers. For Anthropic, `top_p` is silently dropped when `temperature` is also set, consistent with the mutual-exclusivity rule enforced by that provider's API.
- **Real-API embedding integration tests** — `tests/integration/test_embedding_real.py` covers all embedding providers (OpenAI, Google, Vertex AI, Azure, Jina, Voyage, Mistral, Transformers, Ollama, OpenRouter, OpenAI-Compatible) with sync, async, and batch embed tests. Task-type translation tested for Google and Jina (native task param). Gated by `@pytest.mark.release`; excluded from default test runs.
- **Mistral TTS provider** — `MistralTextToSpeechModel` using the Voxtral (`voxtral-mini-tts-2603`) model. Supports `pcm`, `wav`, `mp3`, `flac`, and `opus` response formats. Reuses the existing `MISTRAL_API_KEY` environment variable. Voice discovery via `available_voices` calls `GET /v1/audio/voices`.
- **Mistral Speech-to-Text provider** — new `MistralSpeechToTextModel` supporting `voxtral-mini-latest` (default) and `voxtral-small-latest`. Unlike OpenAI Whisper, Mistral returns the detected language in the response body, which is surfaced as `TranscriptionResponse.language`. Accessible via `AIFactory.create_speech_to_text("mistral")`.
- **`TranscriptionResponse.provider`** — STT responses now expose the originating provider name as an optional field, matching the existing `AudioResponse.provider` field. All STT providers (`openai`, `elevenlabs`, `azure`) already passed this kwarg, but Pydantic was silently dropping it. Existing callers continue to work unchanged. (#126)
- **Release-gated integration tests for chat completion** — Added `tests/integration/test_chat_completion_real.py` with sync/async and streaming coverage across all LLM providers (OpenAI, Anthropic, Google, Vertex, Azure, Mistral, Ollama, Groq, OpenRouter, Perplexity, DeepSeek, xAI, DashScope, MiniMax).

### Changed

- **`ARCHITECTURE.md` — new principle "Unsupported Response Fields Stay `None`".** When a provider's native endpoint doesn't return the data required for a common-type field (timestamped segments, word-level timing, speaker diarization, etc.), leave the field as `None` and document the provider as "unsupported"; do not synthesize via prompt-engineering or heuristic aggregation. Pairs with **Per-item Metadata Escape Hatch** and **Demand-Driven Abstraction Extension**. Originates from issue #185. (#195)
- **Cross-provider config-dict propagation test suite.** New `tests/providers/test_config_dict_propagation.py` and additions to `tests/test_factory.py` verify that `config={"api_key": ..., "base_url": ...}` reaches every provider's constructor across both direct instantiation and `AIFactory.create_*()`. 38 parametrized tests cover LLM, embedding, reranker, STT, and TTS providers (including provider-specific quirks like Google's hardcoded base_url and Azure's `azure_endpoint`). Closes #91. (#192)
- **Google embedding default model updated from `text-embedding-004` to `gemini-embedding-001`** — `text-embedding-004` was removed from the Google `v1beta` API. `gemini-embedding-001` is the current recommended model (3072-dimensional output; override with `model_name=` if you need 768-d vectors from `text-embedding-005`). (#177)
- **Test-infrastructure cleanup** — mocked integration tests removed from `tests/integration/` (moved to per-provider test files under `tests/providers/`). A `release` pytest marker introduced: real-API tests are now tagged `@pytest.mark.release`, excluded from the default `uv run pytest` run, and invoked explicitly with `uv run pytest -m release` before each release. Unique `to_langchain()` coverage previously in `tests/integration/` moved to the corresponding per-provider test files. (#166, #141)
- **Ollama `num_ctx` default lowered from 128,000 to 8,192.** The previous 128K default caused out-of-memory errors on consumer GPUs with 8 GB VRAM. 8,192 tokens works reliably on common hardware while still being large enough for typical chat workloads. Override with `config={"num_ctx": N}` when you need a larger context window. (#107)
- **Lint and type-check the codebase clean.** Ruff (`ruff check .`) and mypy (`mypy src/esperanto`) now report zero errors. Most fixes are type-only and do not change runtime behavior. Notable structural changes:
  - `HttpConnectionMixin` now declares `client: httpx.Client` and `async_client: httpx.AsyncClient` as non-Optional. The `Optional[Client] = None` dataclass fields previously redeclared on every provider base class have been removed; clients are still assigned by `_create_http_clients()` during `__post_init__`, so the runtime contract is unchanged.
  - Removed a duplicate `_get_default_model` definition in the Mistral provider (returned the same value as the original).
- **CI: lint/type-check job.** Pull requests now run `ruff check` and `mypy` via a new `.github/workflows/lint.yml` workflow.
- **`types-jsonschema`** added to dev dependencies so `jsonschema` is properly type-checked.
- **Ruff exclusions:** `notebooks/`, `.harny/`, and `examples/` are now excluded from lint runs (the first two are gitignored scratch directories; `examples/` contains illustrative scripts).

### Removed

- **CI: `claude-code-review` workflow** removed entirely. The workflow file `.github/workflows/claude-code-review.yml` is deleted. `cubic-dev-ai` covers automated PR review; the `claude.yml` workflow remains for `@claude` mentions in comments. Closes #138.

### Fixed

- **Google TTS default model switched to `gemini-3.1-flash-tts-preview` (was `gemini-2.5-flash-preview-tts`).** The previous default now returns HTTP 500 INTERNAL from Google's API on every request, regardless of payload shape. The new default works on bare text but rejects the `systemInstruction` quirk from #178, so the payload field is now gated to the legacy `gemini-2.5-*` family via `_needs_system_instruction(model_name)`. Pass `model_name="gemini-2.5-flash-preview-tts"` explicitly to keep the legacy quirk wired up. Applied across all 4 payload sites (sync/async × single-voice/multi-speaker). (#198)
- **`AIFactory.get_provider_models()` accepts a nested `config={...}` dict** matching the provider-creation factory methods. Previously, passing `config={"api_key": ..., "base_url": ...}` was silently dropped, so OpenAI model discovery against custom base URLs (LiteLLM proxies, vLLM, local OpenAI-compatible servers) fell back to `https://api.openai.com/v1/models`. Direct keyword arguments still take precedence over nested config. (#103, #125)
- **Google TTS prompt format** — Added a `systemInstruction` to the Gemini TTS request payload so raw text is accepted by the legacy `gemini-2.5-*` API. Previously, the API rejected bare `contents` text with "Model tried to generate text, but it should only be used for TTS". Superseded by #198 for the new default model. (#178)
- **`_guess_audio_content_type` returns `audio/mpeg` for `.webm`, `.mp4`, `.mpeg` files** — an explicit extension allowlist now maps these video-container extensions to their correct audio MIME types (`audio/webm`, `audio/mp4`, `audio/mpeg`) instead of the generic `audio/mpeg` fallback. (#160)
- **OpenRouter providers send malformed request bodies** — both the LLM and embedding OpenRouter providers were posting payloads via httpx's `data=json.dumps(payload)` instead of `json=payload`. In httpx, `data=` with a string is treated as a form-encoded body (Content-Type `application/x-www-form-urlencoded`), so requests carried JSON bytes with the wrong content type. The four affected call sites now use `json=payload`, which serializes the dict and sets `Content-Type: application/json` automatically. Tests updated to assert on the `json` kwarg so a regression would fail loudly. (#127)
- **`TransformersEmbeddingModel` quantization not applied** — `_initialize_model` was constructing a `quantization_config` dict with `load_in_4bit` / `load_in_8bit` and spreading it as top-level kwargs to `AutoModel.from_pretrained`, an API form that recent transformers versions deprecated in favor of a `BitsAndBytesConfig` object. The provider now constructs `BitsAndBytesConfig(load_in_4bit=..., load_in_8bit=...)` and passes it via `quantization_config=`. Added mocked unit tests (parametrized over 4bit/8bit) that fail if the config stops reaching `from_pretrained`. (#129)
- **`tests/test_deprecation_warnings.py` — 8 tests asserted on warnings without ever triggering them.** Each test created a model instance, then entered a `warnings.catch_warnings(record=True)` block but never accessed the deprecated `.models` property inside the block, so the recorded list was always empty and `assert len(w) == 1` always failed. The tests now bind the instance to a variable and call `model.models` inside the `with` block, so the deprecation warning is actually captured. The file is also added back into the gated test scope (`.github/workflows/test.yml` and the `CLAUDE.md` validator command), and the "known-broken tests" note in `CLAUDE.md` is removed since it no longer applies. (#130)
- **Streaming providers passed `list[dict]` to `DeltaMessage.tool_calls` (typed `list[ToolCall]`).** Four streaming LLM providers (Anthropic, Google, Vertex, Ollama) constructed `DeltaMessage(tool_calls=...)` with raw dicts. Pydantic was coercing them to `ToolCall` via field validators at runtime, so tests passed, but the type contract was wrong — downstream consumers couldn't safely call `delta.tool_calls[0].function.name`. All four streaming normalizers now build proper `ToolCall(id=..., type=..., function=FunctionCall(...), index=...)` objects, mirroring the non-streaming path in each provider. The four `# type: ignore[arg-type/list-item]` stopgaps and their TODO comments are removed. Tests assert `isinstance(tool_call, ToolCall)` so a regression would fail loudly. (#128)
- **Embedding providers crash with opaque TypeError on null values from OpenAI-compatible endpoints.** When an upstream embeddings endpoint returns `null` for a vector (or an element within a vector) — typical of llama.cpp `llama-server` when the input is too short or contains only special tokens — the response-parsing list comprehensions called `float(None)`, which raised `TypeError` and was re-wrapped as a generic `RuntimeError: Failed to generate embeddings: ...`. Affected providers: `openai`, `openai_compatible`, `azure`, `ollama`, `mistral`, `voyage`, `jina` (and by inheritance `openrouter`, `deepseek`, `xai`, etc.). Each now enumerates the response, detects null embeddings, empty vectors, or null elements, and raises a clear `RuntimeError` that names the input index and suggests filtering very short inputs. Jina previously silently skipped null embeddings (data loss); it now raises consistent with the rest. (#119)

## [2.20.1] - 2026-04-13

### Fixed

- **Ollama thinking models return empty content** — Models like Qwen 3.5 that return a separate `thinking` field in the JSON response (instead of inline `<think>` tags) now have their thinking content correctly merged into the response. Use `message.cleaned_content` for the actual response and `message.thinking` for the reasoning trace. (#112)
- **Trailing slash in base URL causes double-slash and 301 redirect** — All providers now strip trailing slashes from `base_url` during HTTP client initialization, preventing double-slash URLs (e.g., `http://localhost:11434//api/chat`) that caused silent failures with empty responses. (#113)

## [2.20.0] - 2026-03-21

### Added

- **OpenAI-compatible provider profiles** — config-driven virtual providers that eliminate the need for separate Python classes for each OpenAI-compatible endpoint. Add a new provider with 6 lines of config instead of a new file. Users can also register custom profiles at runtime via `AIFactory.register_openai_compatible_profile()`.
- **DashScope (Qwen) provider** — Alibaba Cloud's Qwen models via OpenAI-compatible profile (`qwen-turbo`, `qwen-plus`, `qwen-max`).
- **MiniMax provider** — MiniMax models via OpenAI-compatible profile (`MiniMax-M2.5`, `MiniMax-M2.5-highspeed` with 204K context).
- **`OpenAICompatibleProfile`** exported from `esperanto` for custom provider registration.
- **`ARCHITECTURE.md`** — design principles and contributor guide for the project.
- **`CONTRIBUTING.md`** — rewritten with practical guidance, provider addition checklist, and link to ARCHITECTURE.md.

### Changed

- **DeepSeek and xAI providers migrated to profiles** — both now use `OpenAICompatibleLanguageModel` configured by profile data instead of dedicated provider classes. The factory API is unchanged: `AIFactory.create_language("deepseek", ...)` works exactly as before.
- **`OpenAICompatibleLanguageModel._normalize_response` now extracts tool calls** — previously tool_calls in API responses were silently dropped. This was a pre-existing bug that surfaced during the migration.

### Deprecated

- **`DeepSeekLanguageModel` direct instantiation** — use `AIFactory.create_language("deepseek", ...)` instead. Direct import still works but emits `DeprecationWarning`.
- **`XAILanguageModel` direct instantiation** — use `AIFactory.create_language("xai", ...)` instead. Direct import still works but emits `DeprecationWarning`.

## [2.19.7] - 2026-03-11

### Fixed

- **Azure embedding provider ignores `api_key` and `base_url` from config** - Fixed `AzureEmbeddingModel` reading `api_key` and `base_url` from `kwargs` instead of `self.*`, causing config-provided values to be silently ignored.
- **Embedding providers have redundant `kwargs.get()` fallbacks** - Cleaned up dead code in OpenAI, Voyage, Google, and Jina embedding providers that redundantly read `api_key`/`base_url` from `kwargs` after the base class already set them on `self.*`.

## [2.19.6] - 2026-03-11

### Fixed

- **OllamaEmbeddingModel ignores `base_url` from config** - Fixed `OllamaEmbeddingModel.__post_init__` reading `base_url` from `kwargs` instead of `self.base_url`, causing config-provided and factory-provided base URLs to be silently overwritten by the environment variable fallback or localhost default.

## [2.19.5] - 2026-03-10

### Fixed

- **OpenAI-compatible embeddings return base64 instead of float** - Added `encoding_format: "float"` to OpenAI-compatible embedding payloads (both sync and async). Some providers (e.g., OpenRouter) return base64-encoded embeddings when `encoding_format` is not explicitly set, causing `"could not convert string to float"` errors at parse time.

### Changed

- **Azure documentation: recommend latest API version** - Updated all Azure provider documentation examples to recommend `2024-10-21` (latest stable) instead of the outdated `2024-02-01`.

## [2.19.4] - 2026-02-17

### Fixed

- **TTS `response_format` and `content_type` support** - OpenAI-compatible TTS providers now correctly pass `response_format` in the API request and map it to the appropriate MIME type in `AudioResponse.content_type`. Previously, `response_format` was never sent and `content_type` was always hardcoded to `"audio/mp3"`, causing failures when providers return non-MP3 audio (e.g., WAV from mlx-audio/Kokoro).
  - Affected providers: OpenAI, OpenAI-compatible, Azure TTS
  - Default behavior unchanged: omitting `response_format` still defaults to `"mp3"`

## [2.19.2] - 2026-02-14

### Fixed

- **TTS Factory Config Support** - Aligned `create_text_to_speech()` signature with other factory methods by adding `config` dict parameter. Previously, `config={"api_key": "..."}` was silently ignored, causing authentication failures for callers using the standard config pattern.

### Deprecated

- Direct `api_key` and `base_url` parameters on `create_text_to_speech()` — use `config={"api_key": "...", "base_url": "..."}` instead.
- Removed `api_key` parameter from `create_tts()` deprecated alias.

## [2.19.1] - 2026-02-12

### Fixed

- **Config Dict API Key Resolution in Embedding Providers** - Fixed embedding providers ignoring `api_key` passed via config dict
  - Affected providers: OpenAI, Google, Jina, Voyage (embedding)
  - Providers now correctly honor API keys resolved from config before env fallback
  - Added regression tests to ensure `config={"api_key": "..."}` works consistently

## [2.19.0] - 2026-02-07

### Added

- **Vertex AI Credentials Support** - Added `credentials_file` parameter and full credentials priority chain
  - Supports explicit service account JSON file via `credentials_file` parameter
  - Supports `GOOGLE_APPLICATION_CREDENTIALS` environment variable
  - Supports Application Default Credentials (ADC) via `google.auth.default()`
  - Falls back to `gcloud` CLI when `google-auth` is not installed

### Changed

- **Vertex AI LangChain Migration** - Migrated from deprecated `ChatVertexAI` to `ChatGoogleGenerativeAI`
  - Uses `langchain-google-genai` (already a dependency) instead of `langchain-google-vertexai`
  - Removed `langchain-google-vertexai` from dev dependencies
  - LangChain model instances are now cached (matching Google provider pattern)

- **Proxy Configuration** - Simplified proxy handling by delegating entirely to httpx
  - Esperanto now uses standard environment variables: `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`
  - **BREAKING**: Removed `ESPERANTO_PROXY` environment variable support
  - **BREAKING**: Removed `config={"proxy": "..."}` parameter support
  - Migration: Replace `ESPERANTO_PROXY` with `HTTP_PROXY` and `HTTPS_PROXY`

## [2.17.2] - 2026-01-24

### Fixed

- **LangChain Connection Error from Garbage Collection** - Fixed "Connection error" when using `to_langchain()` (#73)
  - When Esperanto model was garbage collected, shared httpx clients were closed, breaking LangChain
  - Now creates fresh httpx clients for LangChain with same configuration (timeout, SSL, proxy)
  - Affected providers: OpenAI, Groq, Perplexity, OpenAI-compatible, Azure
  - Fixes: lfnovo/open-notebook#460

## [2.17.1] - 2026-01-24

### Fixed

- **Config Dict API Key Not Unpacked** - Fixed providers ignoring `api_key` passed via config dict (#68)
  - Affected providers: OpenRouter, DeepSeek, xAI (LLM), Groq (STT)
  - These providers inherit from OpenAI-compatible parent classes and were checking for `api_key` before the config dict was unpacked
  - Now correctly extracts `api_key` and `base_url` from config dict before setting provider defaults
  - Example that now works:
    ```python
    model = AIFactory.create_language(
        "openrouter",
        "anthropic/claude-3.5-sonnet",
        config={"api_key": "sk-or-v1-xxxxx"}
    )
    ```

## [2.17.0] - 2026-01-23

### Added

- **Unified Tool Calling** - Added tool/function calling support across all LLM providers (#67)
  - Define tools once using `Tool` and `ToolFunction` types, use with any provider
  - Consistent interface: `chat_complete(messages, tools=tools)`
  - Support for `tool_choice` parameter: `"auto"`, `"required"`, `"none"`, or specific tool
  - Support for `parallel_tool_calls` parameter
  - Multi-turn conversations with tool results (`role="tool"` messages)
  - Tool call validation with `validate_tool_calls=True` parameter
  - New types: `Tool`, `ToolFunction`, `ToolCall`, `FunctionCall`, `ToolCallValidationError`
  - Validation utilities: `validate_tool_call()`, `validate_tool_calls()`, `find_tool_by_name()`
  - Tested providers: OpenAI, Anthropic, Google, Groq, Mistral, DeepSeek, xAI, OpenRouter, Azure, Ollama
  - Full documentation at `docs/features/tool-calling.md`
  - Examples at `examples/tool_calling/`

- **Real Integration Tests for Tool Calling** - Added tests that call actual APIs (#71)
  - Validates tool calling works correctly across 10 providers
  - Tests both basic tool calls and multi-turn conversations
  - Perplexity skipped (doesn't support tool calling)

### Fixed

- **Streaming Validation Warning** - Added warning when `validate_tool_calls=True` is used with streaming (#71)
  - Tool call validation requires the complete response
  - Now emits `UserWarning` instead of silently ignoring the parameter
  - Affects all providers consistently

### Changed

- Moved mocked tool calling tests from `tests/integration/` to `tests/unit/`

## [2.16.0] - 2026-01-21

### Added

- **Ollama Context Window Configuration** - Added `num_ctx` support for Ollama provider
  - Default context window increased to 128,000 tokens (Ollama's default of 2,048 was causing context truncation)
  - Configurable via `config={"num_ctx": 32768}`
  - Passed to LangChain's ChatOllama via `to_langchain()`

- **Ollama Keep Alive Configuration** - Added `keep_alive` support for Ollama provider
  - Controls how long models stay loaded in memory
  - No default set (doesn't force memory usage on users)
  - Examples: `"5m"` (5 minutes), `"0"` (unload immediately), `"-1"` (keep indefinitely)
  - Configurable via `config={"keep_alive": "10m"}`

## [2.15.0] - 2026-01-16

### Added

- **Message Thinking Properties** - Added `thinking` and `cleaned_content` properties to `Message` class
  - `thinking`: Extracts content inside `<think>` tags (reasoning trace from models like Qwen3, DeepSeek R1)
  - `cleaned_content`: Returns content with `<think>` tags removed (actual response)
  - Multiple `<think>` blocks are concatenated
  - Returns `None` for `thinking` if no tags present

## [2.14.1] - 2026-01-16

### Fixed

- **LM Studio Compatibility** - Fixed `response_format` parameter rejection by LM Studio (#46)
  - LM Studio only supports `json_schema` response format, not `json_object`
  - Added automatic detection for LM Studio (port 1234 heuristic)
  - Added graceful degradation: retries without `response_format` if endpoint rejects it
  - Affects both direct API calls and LangChain integration
  - See also: [lmstudio-ai/lmstudio-bug-tracker#189](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/189)

## [2.14.0] - 2026-01-16

### Added

- **Proxy Configuration** - Added HTTP proxy support for all provider connections
  - Configuration via environment variable: `ESPERANTO_PROXY`
  - Configuration via config dict: `config={"proxy": "http://proxy:8080"}`
  - Supports HTTP, HTTPS, and authenticated proxies
  - Priority order: config dict > environment variable > none
  - Example:
    ```python
    # Via environment variable
    export ESPERANTO_PROXY="http://proxy.example.com:8080"

    # Via config dict
    model = AIFactory.create_language(
        "openai", "gpt-4",
        config={"proxy": "http://proxy.example.com:8080"}
    )
    ```

### Changed

- Updated dependencies to latest versions
- General codebase cleanup and maintenance

### Fixed

- **HTTP Client Resource Management** - Fixed async client not being properly closed when deleting model instances (#60)
  - Added `HttpConnectionMixin` consolidating timeout, SSL, and client lifecycle management
  - Providers now support context managers (`with model:` and `async with model:`)
  - Added explicit `close()` and `aclose()` methods for resource cleanup
  - Destructor now properly cleans up sync clients

## [2.13.0] - 2026-01-04

### Changed

- **Dependency Updates** - Updated all dependencies to latest major versions (#55)

### Fixed

- Fixed CONTRIBUTING.md to use correct `uv sync` command for PEP735 dependency groups (#54)
- Fixed unused `openai` import that could cause errors in tests (#53)

## [2.12.1] - 2025-12-15

### Fixed

- **Ollama LangChain JSON Format** - Fixed `OllamaLanguageModel.to_langchain()` to correctly pass `format="json"` when `structured={"type": "json"}` is configured (#49)

## [2.12.0] - 2025-12-14

### Fixed

- **SSL Configuration for LangChain** - Extended SSL verification configuration to all LangChain integrations (#47)
  - Anthropic, Groq, Mistral, and Ollama providers now pass SSL settings to LangChain

## [2.11.0] - 2025-12-14

### Added

- **SSL Verification Configuration** - Added ability to disable SSL verification or use custom CA bundles (#45)
  - See [2.9.1] for full feature documentation (feature was backported)

## [2.10.0] - 2025-11-27

### Added

- **OpenRouter Embedding Provider** - Access 60+ embedding providers through OpenRouter's unified API (#44)
  - Inherits from `OpenAIEmbeddingModel` following existing patterns
  - Supports `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL` environment variables
  - Model discovery filters embedding models from OpenRouter's `/models` endpoint
  - Example:
    ```python
    model = AIFactory.create_embedding(
        "openrouter",
        "openai/text-embedding-3-small"
    )
    embeddings = model.embed(["Hello", "World"])
    ```

- **Google Speech-to-Text** - Added STT support using Gemini API's audio transcription (#43)
  - Supports `gemini-2.5-flash` and `gemini-2.0-flash` models
  - Base64 audio encoding with automatic MIME type detection
  - Supports MP3, WAV, AIFF, AAC, OGG, FLAC formats
  - Language hints and custom prompts for improved accuracy
  - Example:
    ```python
    model = AIFactory.create_speech_to_text("google", "gemini-2.5-flash")
    response = model.transcribe("audio.mp3", language="en")
    ```

### Fixed

- **Anthropic Temperature/Top-p Conflict** - Fixed issue where passing both `temperature` and `top_p` to Anthropic LangChain integration caused errors (#42, #39)
  - Now prioritizes `temperature` over `top_p` when both are set

## [2.9.2] - 2025-11-11

### Fixed

- **Ollama Embeddings API** - Updated to use newer `/api/embed` endpoint for compatibility with recent Ollama versions (#37)

## [2.9.1] - 2025-11-11

### Added

- **SSL Verification Configuration** - Added ability to disable SSL verification or use custom CA bundles for local providers with self-signed certificates (Ollama, LM Studio, etc.)
  - Configuration priority hierarchy: config dict > environment variables > default (True)
  - Config parameter `verify_ssl` (boolean) to disable SSL verification
  - Config parameter `ssl_ca_bundle` (string path) for custom CA certificates
  - Environment variables `ESPERANTO_SSL_VERIFY` and `ESPERANTO_SSL_CA_BUNDLE`
  - Security warning emitted when SSL verification is disabled
  - Type validation for `verify_ssl` accepts booleans, integers, and common string representations ("true", "false", "yes", "no", "0", "1")
  - Available across all provider types: LLM, Embedding, STT, TTS, Reranker
  - Example:
    ```python
    # Disable SSL verification (development only)
    model = AIFactory.create_language(
        "ollama",
        "llama3",
        config={"verify_ssl": False}
    )

    # Use custom CA bundle (recommended for self-signed certs)
    model = AIFactory.create_language(
        "ollama",
        "llama3",
        config={"ssl_ca_bundle": "/path/to/ca-bundle.pem"}
    )
    ```

## [2.8.0] - 2025-10-25

### Added

- **Azure OpenAI Speech-to-Text Support** - Added Whisper model support via Azure deployments
  - Direct HTTP implementation using httpx (no SDK dependencies)
  - Modality-specific environment variables: `AZURE_OPENAI_API_KEY_STT`, `AZURE_OPENAI_ENDPOINT_STT`, `AZURE_OPENAI_API_VERSION_STT`
  - Fallback to generic Azure environment variables
  - Full async support with `transcribe()` and `atranscribe()` methods
  - Example:
    ```python
    model = AIFactory.create_speech_to_text("azure", "whisper-deployment")
    response = model.transcribe("audio.mp3")
    ```

- **Azure OpenAI Text-to-Speech Support** - Added TTS model support via Azure deployments
  - Direct HTTP implementation using httpx (no SDK dependencies)
  - Modality-specific environment variables: `AZURE_OPENAI_API_KEY_TTS`, `AZURE_OPENAI_ENDPOINT_TTS`, `AZURE_OPENAI_API_VERSION_TTS`
  - Fallback to generic Azure environment variables
  - Supports all OpenAI voices: alloy, echo, fable, onyx, nova, shimmer
  - Full async support with `generate_speech()` and `agenerate_speech()` methods
  - Example:
    ```python
    model = AIFactory.create_text_to_speech("azure", "tts-deployment")
    response = model.generate_speech("Hello!", voice="alloy")
    ```

- **Static Model Discovery** - New `AIFactory.get_provider_models()` method for discovering available models without creating provider instances
  - Supports all 15 providers with intelligent caching (1-hour TTL)
  - Type filtering for multi-model providers (OpenAI)
  - Pass provider-specific configuration (API keys, base URLs, etc.)
  - Example:
    ```python
    # Discover models without creating instances
    models = AIFactory.get_provider_models("openai", api_key="...")

    # Filter by type
    language_models = AIFactory.get_provider_models(
        "openai",
        api_key="...",
        model_type="language"
    )
    ```

- **Model Discovery Functions** - 16 provider-specific discovery functions in `model_discovery.py`:
  - API-based: OpenAI, OpenAI-Compatible, Google/Gemini, Vertex AI, Mistral, Groq, xAI, OpenRouter, Ollama
  - Hardcoded lists: Anthropic, DeepSeek, Perplexity, Jina, Voyage
  - Special cases: Azure (deployments), Transformers (local models)
  - OpenAI-Compatible supports any endpoint implementing the OpenAI API specification (LM Studio, vLLM, custom endpoints)

- **ModelCache Utility** - Thread-safe caching system for model discovery with configurable TTL

### Deprecated

- **`.models` property** on all provider instances (LanguageModel, EmbeddingModel, RerankerModel, SpeechToTextModel, TextToSpeechModel)
  - Will be removed in version 3.0.0
  - Emits `DeprecationWarning` with migration guidance
  - Use `AIFactory.get_provider_models()` instead

See the [3.0 migration guide](docs/migrating-to-3.0.md#model-discovery) for the replacement.

### Internal Changes

- Renamed internal `models()` method to `_get_models()` across all 34 provider implementations
- Added comprehensive test coverage (37 new tests)
- Improved code coverage to 68%

---

### Planned for 3.0.0
- Remove deprecated `.models` property from all provider base classes

---

**For older versions, see Git history.**

[Unreleased]: https://github.com/lfnovo/esperanto/compare/v2.30.0...HEAD
[2.30.0]: https://github.com/lfnovo/esperanto/compare/v2.29.0...v2.30.0
[2.29.0]: https://github.com/lfnovo/esperanto/compare/v2.28.0...v2.29.0
[2.28.0]: https://github.com/lfnovo/esperanto/compare/v2.27.0...v2.28.0
[2.27.0]: https://github.com/lfnovo/esperanto/compare/v2.26.0...v2.27.0
[2.26.0]: https://github.com/lfnovo/esperanto/compare/v2.25.1...v2.26.0
[2.25.1]: https://github.com/lfnovo/esperanto/compare/v2.25.0...v2.25.1
[2.25.0]: https://github.com/lfnovo/esperanto/compare/v2.24.0...v2.25.0
[2.24.0]: https://github.com/lfnovo/esperanto/compare/v2.23.0...v2.24.0
[2.23.0]: https://github.com/lfnovo/esperanto/compare/v2.22.0...v2.23.0
[2.22.0]: https://github.com/lfnovo/esperanto/compare/v2.21.0...v2.22.0
[2.21.0]: https://github.com/lfnovo/esperanto/compare/v2.20.1...v2.21.0
[2.20.1]: https://github.com/lfnovo/esperanto/compare/v2.20.0...v2.20.1
[2.20.0]: https://github.com/lfnovo/esperanto/compare/v2.19.7...v2.20.0
[2.19.7]: https://github.com/lfnovo/esperanto/compare/v2.19.6...v2.19.7
[2.19.6]: https://github.com/lfnovo/esperanto/compare/v2.19.5...v2.19.6
[2.19.5]: https://github.com/lfnovo/esperanto/compare/v2.19.4...v2.19.5
[2.19.4]: https://github.com/lfnovo/esperanto/compare/v2.19.3...v2.19.4
[2.19.2]: https://github.com/lfnovo/esperanto/compare/v2.19.1...v2.19.2
[2.19.1]: https://github.com/lfnovo/esperanto/compare/v2.19.0...v2.19.1
[2.19.0]: https://github.com/lfnovo/esperanto/compare/v2.18.0...v2.19.0
[2.17.2]: https://github.com/lfnovo/esperanto/compare/v2.17.1...v2.17.2
[2.17.1]: https://github.com/lfnovo/esperanto/compare/v2.17.0...v2.17.1
[2.17.0]: https://github.com/lfnovo/esperanto/compare/v2.16.0...v2.17.0
[2.16.0]: https://github.com/lfnovo/esperanto/compare/v2.15.0...v2.16.0
[2.15.0]: https://github.com/lfnovo/esperanto/compare/v2.14.0...v2.15.0
[2.14.1]: https://github.com/lfnovo/esperanto/compare/v2.14.0...1b0efca7615b118067abfc9eaa3b556cf636497a
[2.14.0]: https://github.com/lfnovo/esperanto/compare/v2.13.0...v2.14.0
[2.13.0]: https://github.com/lfnovo/esperanto/compare/v2.12.1...v2.13.0
[2.12.1]: https://github.com/lfnovo/esperanto/compare/v2.12.0...v2.12.1
[2.12.0]: https://github.com/lfnovo/esperanto/compare/v2.11.0...v2.12.0
[2.11.0]: https://github.com/lfnovo/esperanto/compare/v2.10.0...v2.11.0
[2.10.0]: https://github.com/lfnovo/esperanto/compare/v2.9.2...v2.10.0
[2.9.2]: https://github.com/lfnovo/esperanto/compare/v2.9.1...v2.9.2
[2.9.1]: https://github.com/lfnovo/esperanto/compare/v2.9.0...v2.9.1
[2.8.0]: https://github.com/lfnovo/esperanto/compare/v2.7.1...v2.8.0
