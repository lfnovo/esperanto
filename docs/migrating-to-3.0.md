# Preparing for Esperanto 3.0

Run your application tests with `python -W default::DeprecationWarning -m pytest`.
The replacements below work in 2.x. The first column shows the old spelling
so you can search for it in your code. All removals target 3.0.

| Existing code | Replacement | First documented deprecation |
| --- | --- | --- |
| `model.models` | `AIFactory.get_provider_models("openai", api_key=key, base_url=url)` | 2.8.0 |
| `AIFactory.create_llm("openai", name)` | `AIFactory.create_language("openai", name)` | Earlier warning, removal target added in Unreleased |
| `AIFactory.create_stt("openai", name)` | `AIFactory.create_speech_to_text("openai", name)` | Same as above |
| `AIFactory.create_tts("openai", name)` | `AIFactory.create_text_to_speech("openai", name)` | Same as above |
| `AIFactory.create_text_to_speech("openai", name, api_key=key, base_url=url)` | `AIFactory.create_text_to_speech("openai", name, config={"api_key": key, "base_url": url})` | 2.19.2 |
| `OpenAICompatibleProfile(**settings, default_model=name)` | `OpenAICompatibleProfile(**settings, default_models={"language": name})` | 2.25.0 |
| `DeepSeekLanguageModel(model_name=name)` | `AIFactory.create_language("deepseek", name)` | 2.20.0 |
| `XAILanguageModel(model_name=name)` | `AIFactory.create_language("xai", name)` | 2.20.0 |
| `message.function_call["name"]` | `message.tool_calls[0].function.name` for a confirmed single tool call | Access warning in Unreleased |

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

## Transformers reranker failures

In 2.x, a local scorer exception produces equal scores and a `DeprecationWarning`.
Starting with 3.0, `rerank` and `arerank` will raise `RuntimeError` on scoring
failure. Decide whether to propagate that error or keep the original retrieval
order. An application that accepts unranked results can prepare now.

```python
try:
    ranking = reranker.rerank(query, documents)
except RuntimeError:
    ordered = list(documents)
else:
    ordered = [documents[item.index] for item in ranking.results]
```

For async callers, use `ranking = await reranker.arerank(query, documents)`
inside the same `try` block. Equal scores can also be valid ties. Do not use
them to detect failures.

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
