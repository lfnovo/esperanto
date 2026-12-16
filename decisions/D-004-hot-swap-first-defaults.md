---
id: D-004
title: "Default parameters make provider hot-swap work"
status: active
refines: ["D-001"]
---

# D-004: Default parameters make provider hot-swap work

## Context
A provider's native default can break the parity promise (e.g. Ollama's 2048 `num_ctx` failing chats that worked on cloud providers).

Origin: [#107](https://github.com/lfnovo/esperanto/issues/107), [#101](https://github.com/lfnovo/esperanto/issues/101).

## Decision
Esperanto picks default runtime parameters (such as Ollama's `num_ctx`) that make typical workloads succeed after a provider swap, even when that overrides the provider's own default. Users can always override via config or per call. This decision covers parameters only; default models are a separate question (#355).

## Alternatives considered
- Mirror each provider's native defaults: rejected, swapping providers would break user code.

## Consequences
- Typical workloads keep working after a provider swap with no code changes.
