---
id: D-003
title: "Model quirks are sanitized; unsupported features raise"
status: active
kind: decision
date: 2026-05-01
refines: ["D-002"]
governs: ["chat"]
origin: ["#100"]
---

# D-003: Model quirks are sanitized; unsupported features raise

## Context
Some models reject combinations of otherwise-supported parameters (e.g. Claude 4.x rejecting `temperature` + `top_p` together).

## Decision
A request-shape quirk of a specific model is sanitized silently by the provider's request-builder, with a debug log. A feature the provider does not support at all raises a clear error ([D-002](D-002-graceful-degradation.md)).

## Alternatives considered
- Raise on quirks too: rejected, users would need to know per-model quirks, which defeats [D-001](D-001-provider-parity.md).

## Consequences
- Request-builders own a list of known quirks per model.
