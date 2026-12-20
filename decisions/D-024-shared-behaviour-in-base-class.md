---
id: D-024
title: "Shared behaviour lives in the base class; providers declare their limits"
status: active
refines: [D-001]
---

# D-024: Shared behaviour lives in the base class; providers declare their limits

## Context
When each provider implements a cross-provider behaviour on its own, the implementations drift: one splits large inputs and another fails, one honours the timeout setting and another ignores it. Switching providers then changes behaviour, which breaks [D-001](D-001-provider-parity.md).

## Decision
Behaviour that every provider of a model type must have is implemented once, in the base class or a shared mixin. A provider declares only what differs: its limits and its quirks, as class attributes or small overrides. Splitting large embedding inputs into batches is the reference case: the base class does the batching and each provider sets `MAX_BATCH_SIZE`; the user can lower it through configuration.

## Alternatives considered
- Each provider implements the behaviour itself: rejected, implementations drift and new providers forget it.
- A helper each provider must remember to call: rejected, forgetting it fails silently.
