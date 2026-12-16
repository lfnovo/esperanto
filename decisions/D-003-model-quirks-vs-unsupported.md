---
id: D-003
title: "Model quirks are sanitized with a warning; unsupported features raise"
status: active
refines: ["D-002"]
---

# D-003: Model quirks are sanitized with a warning; unsupported features raise

## Context
Some models reject combinations of otherwise-supported parameters (e.g. Claude 4.x rejecting `temperature` + `top_p` together).

Origin: [#100](https://github.com/lfnovo/esperanto/issues/100).

## Decision
A request-shape quirk of a specific model is sanitized by the provider's request-builder, and Esperanto emits a warning naming the parameter it dropped and why, so the caller knows the request changed. A feature the provider does not support at all raises a clear error ([D-002](D-002-graceful-degradation.md)).

## Alternatives considered
- Raise on quirks too: rejected, users would need to know per-model quirks, which defeats [D-001](D-001-provider-parity.md).
- Sanitize silently with a debug log (the behavior before this decision): rejected, a caller who passes `temperature` and `top_p` never learns that one was dropped, and the answer changes without notice.

## Consequences
- Request-builders own a list of known quirks per model.
- The current code logs at debug level; moving it to a warning is a follow-up change. [#323](https://github.com/lfnovo/esperanto/issues/323) is a live case.
