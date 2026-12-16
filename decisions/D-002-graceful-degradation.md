---
id: D-002
title: "Graceful degradation raises a clear error"
status: active
refines: ["D-001"]
---

# D-002: Graceful degradation raises a clear error

## Context
Some providers genuinely cannot support a feature. If Esperanto ignored the request or returned something that looks like a result, the caller would believe it ran.

## Decision
When a provider cannot honor a feature, raise a clear error. Never ignore it silently and never return something that looks like a result but is not.

## Alternatives considered
- Silently skip the unsupported parameter: rejected, the user believes it ran.

## Consequences
- Users learn about a gap at call time, before they ship, instead of from wrong results in production.
