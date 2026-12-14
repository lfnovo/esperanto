---
id: D-010
title: "Per-item metadata escape hatch"
status: active
kind: decision
date: 2026-05-03
refines: ["D-001"]
pairs_with: ["D-006"]
governs: ["speech-to-text", "reranking", "chat"]
origin: ["#146"]
---

# D-010: Per-item metadata escape hatch

## Decision
In collections of items returned by providers (segments, results, chunks), only universal fields are typed attributes. Provider-specific extras go in an optional `metadata` dict on the item. A field is promoted from `metadata` only when 2+ providers expose it with compatible semantics.

## Alternatives considered
- Promote provider extras to typed fields: rejected, other providers would have to fake or null-fill them.
