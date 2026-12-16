---
id: D-010
title: "Per-item metadata escape hatch"
status: active
refines: ["D-001"]
pairs_with: ["D-006"]
---

# D-010: Per-item metadata escape hatch

## Context
Provider-specific extras on returned items vary widely: Whisper returns six numeric fields per segment, Mistral one, Google speaker IDs. Promoting any of them to a typed field breaks parity for providers that lack it and forces every new provider to fake or null-fill it.

Origin: [#146](https://github.com/lfnovo/esperanto/issues/146).

## Decision
In collections of items returned by providers (segments, results, chunks), only universal fields are typed attributes. Provider-specific extras go in an optional `metadata` dict on the item. A field is promoted from `metadata` only when 2+ providers expose it with compatible semantics.

## Alternatives considered
- Promote provider extras to typed fields: rejected, other providers would have to fake or null-fill them.
