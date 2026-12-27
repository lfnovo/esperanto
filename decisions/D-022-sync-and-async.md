---
id: D-022
title: "Every call exists in a sync and an async form"
status: active
refines: [D-001]
---

# D-022: Every call exists in a sync and an async form

## Context
Esperanto is used both in scripts and in async applications (web servers, agents). A provider that only offers one form forces the user to change code when switching providers, which breaks [D-001](D-001-provider-parity.md).

## Decision
Every public operation of every model type has a synchronous method and an asynchronous one with the same parameters and the same return type (`chat_complete` / `achat_complete`, `embed` / `aembed`). For remote providers the async form is truly asynchronous, not the sync call wrapped in a thread; local models, which have no async runtime, run the sync work in an executor. A provider is complete only when it implements both.

## Alternatives considered
- Sync only, leaving async to the user: rejected, async applications would block or wrap every call.
- Async only: rejected, it makes simple scripts harder for no gain.
