---
id: D-011
title: "Unsupported response fields stay None"
status: active
refines: ["D-002"]
pairs_with: ["D-006"]
---

# D-011: Unsupported response fields stay None

## Context
Some providers do not return data that a common-type field expects: a transcription endpoint that returns only text has no timestamped `segments`. Filling the field anyway (splitting on punctuation, fixed-N-second windows) produces data that is type-indistinguishable from real data; consumers who trust the field learn it is fake only when timestamps drift or the provider changes its free text.

Origin: [#185](https://github.com/lfnovo/esperanto/issues/185).

## Decision
When a provider's response does not contain the data for a common-type field, leave it `None` and document the provider as unsupported for it. Never derive data that the provider did not send, by prompts, parsing or heuristics.

Extracting data the provider did send is normalization, not synthesis: reasoning a model emits inside `<think>` tags, or in a separate field, is mapped to `Message.thinking`. The line is between moving data that is in the response and inventing data that is not.

This covers fields of a response that succeeded. A feature the caller *requests* and the provider cannot honor raises an error instead ([D-002](D-002-graceful-degradation.md)): the request cannot be served, while here the rest of the response is real and stays useful.

## Alternatives considered
- Heuristic fill (split on punctuation, fixed windows): rejected, fabricated data is type-indistinguishable from real data.

## Consequences
- The provider's page in `docs/providers/` says what is unsupported.
- When a provider's native endpoint starts returning the data, the field is populated then, never before.
