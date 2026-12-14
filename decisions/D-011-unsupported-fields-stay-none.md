---
id: D-011
title: "Unsupported response fields stay None"
status: active
refines: ["D-002"]
pairs_with: ["D-006"]
---

# D-011: Unsupported response fields stay None

## Context
Origin: [#185](https://github.com/lfnovo/esperanto/issues/185).

## Decision
When a provider's endpoint does not return the data for a common-type field, leave it `None` and document the provider as unsupported for it. Never synthesize the data with prompts, regex or heuristics.

## Alternatives considered
- Heuristic fill (split on punctuation, fixed windows): rejected, fabricated data is type-indistinguishable from real data.

## Consequences
- Per-provider AGENTS.md lists what is unsupported.
