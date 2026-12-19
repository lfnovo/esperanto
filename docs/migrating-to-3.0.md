# Preparing for Esperanto 3.0

Run your application tests with `python -W default::DeprecationWarning -m pytest`.
The replacements below work in 2.x. The first column shows the old spelling
so you can search for it in your code. All removals target 3.0.

| Existing code | Replacement | First documented deprecation |
| --- | --- | --- |
| `model.models` | `AIFactory.get_provider_models("openai")` | 2.8.0 |
| `AIFactory.create_llm("openai", name)` | `AIFactory.create_language("openai", name)` | Earlier warning, removal target added in Unreleased |
| `AIFactory.create_stt("openai", name)` | `AIFactory.create_speech_to_text("openai", name)` | Same as above |
| `AIFactory.create_tts("openai", name)` | `AIFactory.create_text_to_speech("openai", name)` | Same as above |
| `AIFactory.create_text_to_speech("openai", name, api_key=key, base_url=url)` | `AIFactory.create_text_to_speech("openai", name, config={"api_key": key, "base_url": url})` | 2.19.2 |
| `OpenAICompatibleProfile(**settings, default_model=name)` | `OpenAICompatibleProfile(**settings, default_models={"language": name})` | 2.25.0 |
| `DeepSeekLanguageModel(model_name=name)` | `AIFactory.create_language("deepseek", name)` | 2.20.0 |
| `XAILanguageModel(model_name=name)` | `AIFactory.create_language("xai", name)` | 2.20.0 |
| `message.function_call["name"]` | `[call.function.name for call in message.tool_calls or []]` | Access warning in Unreleased |

## Model discovery

Pass the provider and the same endpoint and credentials you used for the
instance. Filter the catalog by modality when needed.

```python
from esperanto import AIFactory

models = AIFactory.get_provider_models("openai", model_type="language")
```

Verify [discovery support](advanced/model-discovery.md) before switching.
Some profiles, including Z.AI, lack a static catalog. Keep an explicit model
ID for those providers. [Removal of the instance property](https://github.com/lfnovo/esperanto/issues/165)
depends on verifying replacements across providers.

## Tool calls

A message can request several tools. Preserve each ID when returning results.
Reading the legacy field emits a warning. Constructing or serializing a message
with that field still works in 2.x. A legacy delta containing only
`function_call` does not automatically populate `tool_calls`. Verify your
provider sends tool calls before changing your stream consumer.

```python
for call in message.tool_calls or []:
    print(call.id, call.function.name, call.function.arguments)
```

## Changes still under consideration

These proposals have separate rollout steps. Wait for the corresponding
2.x release notes before using the proposed settings.

- [Reranker scores](https://github.com/lfnovo/esperanto/issues/377). Cohere,
  Jina and Voyage currently normalize each result set. The planned 2.x option
  `config={"normalize_scores": True}` preserves this behaviour.
  `config={"normalize_scores": False}` would return provider scores and become
  the 3.0 default. Recheck thresholds against representative queries first.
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
