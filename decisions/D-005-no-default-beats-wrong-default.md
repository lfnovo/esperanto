---
id: D-005
title: "No default beats a wrong default"
status: active
kind: decision
date: 2026-07-17
refines: ["D-004"]
governs: ["choose-models"]
origin: ["#230"]
---

# D-005: No default beats a wrong default

## Context
Bring-your-own-model servers (oMLX, Ollama) serve whatever the user loaded. A generic placeholder default turns a clear configuration error into an opaque 404.

## Decision
Where no default can be correct for every endpoint behind the same interface, raise a clear error naming the provider and asking for an explicit model.

## Alternatives considered
- Fall back to a common model name (`whisper-1`, `text-embedding-3-small`): rejected, it fails late and confusingly.

## Consequences
- `_get_default_model()` may legitimately raise.
