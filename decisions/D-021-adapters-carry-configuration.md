---
id: D-021
title: "Framework adapters carry the model's whole configuration"
status: active
refines: ["D-016"]
---

# D-021: Framework adapters carry the model's whole configuration

## Context
`to_langchain()` dropped configuration three times: [#290](https://github.com/lfnovo/esperanto/issues/290), [#308](https://github.com/lfnovo/esperanto/issues/308), [#311](https://github.com/lfnovo/esperanto/issues/311). Each fix added a test, which protects the existing options, but whoever adds a new configuration option does not know they must carry it into the adapter.

## Decision
An adapter to another framework carries the model's whole configuration. A new configuration option enters every adapter in the same PR, with a test per provider.

## Alternatives considered
- Tests alone: rejected, they protect the options that exist, not the next one.

## Consequences
- A PR that adds a configuration option and leaves an adapter untouched is incomplete.
