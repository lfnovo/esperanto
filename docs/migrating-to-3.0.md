# Preparing for Esperanto 3.0

Run your application tests with `python -W default::DeprecationWarning -m pytest`.
The replacements below work in 2.x. The first column shows the old spelling
so you can search for it in your code. All removals target 3.0.

| Existing code | Replacement | First documented deprecation |
| --- | --- | --- |
| `_config=` on language, embedding and reranker constructors | Drop the ignored argument or use `config=` to apply options | Unreleased |
| `JinaEmbeddingModel(base_url="https://api.jina.ai/v1/embeddings")` | `JinaEmbeddingModel(base_url="https://api.jina.ai/v1")` | Unreleased |
| `model.models` | `AIFactory.get_provider_models("openai", api_key=key, base_url=url)` | 2.8.0 |
| `AIFactory.create_llm("openai", name)` | `AIFactory.create_language("openai", name)` | Earlier warning, removal target added in Unreleased |
| `AIFactory.create_stt("openai", name)` | `AIFactory.create_speech_to_text("openai", name)` | Same as above |
| `AIFactory.create_tts("openai", name)` | `AIFactory.create_text_to_speech("openai", name)` | Same as above |
| `AIFactory.create_text_to_speech("openai", name, api_key=key, base_url=url)` | `AIFactory.create_text_to_speech("openai", name, config={"api_key": key, "base_url": url})` | 2.19.2 |
| `OpenAICompatibleProfile(**settings, default_model=name)` | `OpenAICompatibleProfile(**settings, default_models={"language": name})` | 2.25.0 |
| `DeepSeekLanguageModel(model_name=name)` | `AIFactory.create_language("deepseek", name)` | 2.20.0 |
| `XAILanguageModel(model_name=name)` | `AIFactory.create_language("xai", name)` | 2.20.0 |
| `message.function_call["name"]` | `message.tool_calls[0].function.name` for a confirmed single tool call | Access warning in Unreleased |
| `model.clean_config()` on language models | Read the attributes you need, for example `model.temperature` | Unreleased |
| `AVAILABLE_VOICES` on OpenAI, OpenAI-compatible, OpenRouter, Azure and xAI text-to-speech classes | `model.available_voices`. It is empty for OpenAI Realtime models: see OpenAI's documentation for their voices | Unreleased |
| `model.get_supported_tags()` and `COMMON_SSML_TAGS` on text-to-speech classes | No replacement: Esperanto never read them. Check the provider's SSML documentation | Unreleased |

## Model discovery

Pass the provider and the same endpoint and credentials you used for the
instance. Filter the catalog by modality when needed.

```python
from esperanto import AIFactory

# Reuse the values from the existing OpenAI instance.
models = AIFactory.get_provider_models(
    "openai", model_type="language", api_key=model.api_key, base_url=model.base_url
)
```

Verify [discovery support](advanced/model-discovery.md) before switching.
Some profiles, including Z.AI, lack a static catalog. Keep an explicit model
ID for those providers. [Removal of the instance property](https://github.com/lfnovo/esperanto/issues/165)
depends on verifying replacements across providers.

## Tool calls

For single-call consumers, check that `message.tool_calls` contains exactly
one item before reading the first name. If your provider streams legacy
`function_call` deltas, switch its request to the tools API and verify that
it returns `tool_calls` before migrating. Keep your existing 2.x parser for
legacy streams until then.

For multiple calls, preserve each ID when returning results.
Reading the legacy field emits a warning. Constructing or serializing a message
with that field still works in 2.x. A legacy delta containing only
`function_call` does not automatically populate `tool_calls`. Verify your
provider sends tool calls before changing your stream consumer.

```python
for call in message.tool_calls or []:
    print(call.id, call.function.name, call.function.arguments)
```

## Reranker scores

Starting with the unreleased 2.x change for [#377](https://github.com/lfnovo/esperanto/issues/377),
Cohere, Jina and Voyage warn when you omit `normalize_scores`. Set
`config={"normalize_scores": True}` to keep per-call scaling in 3.0.
To adopt the 3.0 default now, set `config={"normalize_scores": False}`
and [recheck thresholds](capabilities/reranking.md#relevance-scores) against
representative queries for your provider and model.

## Unsupported embedding options

Turning on `late_chunking` or `truncate_at_max_length` emits a `UserWarning` on
every provider except Jina and Transformers. 3.0 will raise an error instead. Remove
the option or [switch provider](capabilities/embedding.md#unsupported-options).

## Changes still under consideration

These proposals have separate rollout steps. Wait for the corresponding
2.x release notes before using the proposed settings.

- [Embedding dimensions](https://github.com/lfnovo/esperanto/issues/416).
  Before removing PCA or expansion, ship a 2.x warning. Choose a stable dimension,
  rebuild the index from source documents, and use the same fitted projection
  for documents and queries. Validate retrieval before switching indexes.
- [Message inputs](https://github.com/lfnovo/esperanto/issues/417). Document the
  replacement after [the contract](https://github.com/lfnovo/esperanto/discussions/402)
  is settled and ship the [2.x warning](https://github.com/lfnovo/esperanto/issues/387)
  before enforcing stricter validation.
- [Default models](https://github.com/lfnovo/esperanto/issues/418). Migration
  guidance depends on the defaults decision.
