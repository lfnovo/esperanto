---
id: D-011
title: "Unsupported response fields stay None"
status: active
kind: decision
date: 2026-05-12
refines: ["D-002"]
pairs_with: ["D-006"]
governs: ["speech-to-text", "reranking", "chat"]
origin: ["#185"]
---

# D-011: Unsupported response fields stay None

## Decision
When a provider's endpoint does not return the data for a common-type field, leave it `None` and document the provider as unsupported for it. Never synthesize the data with prompts, regex or heuristics.

## Alternatives considered
- Heuristic fill (split on punctuation, fixed windows): rejected, fabricated data is type-indistinguishable from real data.

## Consequences
- Per-provider AGENTS.md lists what is unsupported.
