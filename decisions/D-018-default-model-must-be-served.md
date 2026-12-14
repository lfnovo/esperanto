---
id: D-018
title: "The default model must be one the provider still serves"
status: pending
refines: ["D-004"]
decided_by: "The team decides whether this becomes a principle and whether a release-time check (a fitness function that calls each provider's model list) enforces it."
---

# D-018: The default model must be one the provider still serves

## Context
Seven fixes so far replaced a default model that a provider had retired: Google embedding ([#186](https://github.com/lfnovo/esperanto/issues/186)), Google TTS ([#198](https://github.com/lfnovo/esperanto/issues/198)), ElevenLabs ([#245](https://github.com/lfnovo/esperanto/issues/245)), Google/Vertex ([#272](https://github.com/lfnovo/esperanto/issues/272)), Anthropic ([#274](https://github.com/lfnovo/esperanto/issues/274)), Groq ([#307](https://github.com/lfnovo/esperanto/issues/307)) and Perplexity ([#310](https://github.com/lfnovo/esperanto/issues/310)). Each was fixed locally; none named the rule.

## Proposed decision
A provider's default model must be one the provider serves today. A release does not ship with a default that the provider's model list no longer returns.

## Open questions
- Is a check at release time enough, or does it need to run on a schedule?
- What happens to a user pinned to an old version when the provider retires its default?
