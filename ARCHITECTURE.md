# Architecture

How Esperanto's pieces fit today, and what a change in one reaches. The reasons are in [`decisions/`](decisions/), one rule per file; an active decision wins over this page.

## Providers

```
AIFactory.create_*(provider, model, config)          factory.py
  -> the profile serves this model type?  yes -> OpenAICompatible*Model    llm/profiles.py
                                          no  -> class in _provider_modules
  -> __post_init__: base defaults -> key, URL, options -> _create_http_clients()
call: resolve options -> build request -> send -> parse -> common type (common_types/)
```

| Layer | Owns |
|---|---|
| Base class per model type | The public methods, option resolution, everything every provider must do |
| Mixins | What crosses model types: transport, profiles, cloud credentials |
| Provider | Its request and response formats, limits and quirks; nothing else |
| Common types | What the caller sees. No provider object gets past them ([D-014](decisions/D-014-common-response-types.md)) |

Every public call has a sync and an async form with the same result ([D-022](decisions/D-022-sync-and-async.md)). `import esperanto` works without any extra installed.

## Transport: HTTP and WebSocket

The provider picks the transport from the model. The caller sees the same method, the same result and the same errors.

- **HTTP is the default.** Send through `self.client` and `self.async_client`; never build a client in a provider. They are created on first use with the resolved timeout and SSL. A client the user injected keeps its own settings.
- **`self._handle_error(response)` turns a failed response into the `RuntimeError`.** The mixin reads the reason; a provider sets `_ERROR_PREFIX`, and overrides the method only for behaviour of its own.
- **The error the caller catches has the `status_code` of a 4xx or 5xx.** Code that raises it another way uses `api_error()` or, when it replaces an error it caught, `wrap_error()`, both in `utils/connect.py`. No HTTP error status, no attribute.
- **WebSocket only when the API offers nothing else** ([D-025](decisions/D-025-base-install-reaches-provider-apis.md)). One session per call, opened and closed inside it. `tts/openai_realtime.py` is the model to follow.
- **A WebSocket does not go through `self.client`**, so it inherits nothing: take the timeout from `_get_timeout()`, SSL from `_get_ssl_verify()` and authentication from the provider's headers. The timeout covers the whole session; in HTTP it covers each phase of a request.
- **Validate before connecting**, on either transport. A failure event, an early close or an empty result is an API error, never an empty success.
- **Never repeat a request that may already have been billed.**

The second provider that needs a WebSocket moves the shared part out of the first ([D-006](decisions/D-006-demand-driven-abstraction.md)).

## Options

Order: call argument, constructor argument, `config`, environment, default ([D-027](decisions/D-027-most-specific-setting-wins.md)). Until 3.0, `config` still wins over a constructor argument in most classes. The environment holds only connection settings: keys, URLs, timeout, SSL.

| Option | Rule |
|---|---|
| Required: key, URL, a model with no sensible default | Missing raises `ValueError` when the model is created ([D-005](decisions/D-005-no-default-beats-wrong-default.md)) |
| Optional | `None` means "not given". Any other value is explicit, `0`, `""` and `False` included, and is sent, adjusted with a warning, or rejected |
| Common to all providers | A named argument in the base class, with the same meaning and units everywhere |
| Specific to one provider | Stays in `config`; it becomes a named argument when two providers share it ([D-006](decisions/D-006-demand-driven-abstraction.md)) |

**LangChain is a second request path.** `to_langchain()` builds the request with the framework's client, so nothing in the native request builder reaches it. Pass every resolved option, defaults included: an option left out is filled by the framework or by an environment variable Esperanto ignores ([D-021](decisions/D-021-adapters-carry-configuration.md)). A new option enters both paths in the same PR, and the test compares the requests they send.

## Differences between models

| The model or provider | Do |
|---|---|
| Calls a parameter by another name | Rename it in the request, silently |
| Rejects a parameter that others accept | Drop or adjust it and warn, naming the parameter ([D-003](decisions/D-003-model-quirks-vs-unsupported.md)). A default the caller did not set is dropped without a warning |
| Cannot do what was asked | Raise ([D-002](decisions/D-002-graceful-degradation.md)) |
| Does not return a common field | Leave `None` ([D-011](decisions/D-011-unsupported-fields-stay-none.md)) |
| Returns more than the common fields | `metadata` on the item ([D-010](decisions/D-010-per-item-metadata.md)) |
| Has a different limit | A class attribute; the base class applies it ([D-024](decisions/D-024-shared-behaviour-in-base-class.md)) |

- When content comes as a list of parts, `content` holds only the answer: the text parts joined in order, with no separator, in complete responses and in deltas. Reasoning and other parts stay out, and the list itself is never turned into text.
- Put the check in one function on the provider, such as `_is_reasoning_model()`, and use it in every path: sync, async, stream and LangChain.
- Match a family or generation, not a list of ids. An unknown model gets the behaviour most likely to work, not an error.
- The same model behaves the same through every provider that serves it: directly, on Azure, through a router or a compatible endpoint. On Azure the deployment name may hide the model, so leave the user a way to say it.

## What your change reaches

Shared code is in the `base.py` of each model type, in `utils/` and in the modules under `providers/` that are not named after a provider. Look there before you fix something in one provider.

Some providers inherit from another; others only look like it. Several speak the OpenAI format without inheriting from `openai.py`, so a fix there does not reach them. List who inherits from whom:

```bash
grep -rnE "^class \w+\(" src/esperanto/providers/
```

- A subclass gets the fix, unless it overrides the method.
- A similar class that does not inherit needs the fix by hand.
- An `openai_compatible` class serves every profile.

Each LLM class writes its own payload, the `normalize` that maps a stream event to a chunk, and `to_langchain()`: that is where a fix gets forgotten. Sending and reading a stream belong to the base class: a streaming request goes through `_stream_post()` / `_astream_post()`, never `client.post()`, which reads the whole body before it returns.

## Three ways to add a provider

| The API is | Add |
|---|---|
| OpenAI-compatible, only URL, key and model filter differ | A profile: a few lines of config, declaring its modalities |
| OpenAI-compatible with behaviour a profile cannot express | A subclass of the OpenAI-compatible class |
| Different message format, auth or response | A class on the base for its model type |

Admission and steps: [CONTRIBUTING.md](CONTRIBUTING.md#new-provider).

## Tests

Files in `tests/providers/` named after a provider test that provider. Files named after a behaviour test it across providers: extend them when you change the behaviour.
