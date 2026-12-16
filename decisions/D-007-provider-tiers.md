---
id: D-007
title: "Providers come in three tiers"
status: active
refines: ["D-001"]
---

# D-007: Providers come in three tiers

## Context
Providers differ in how much of their API is genuinely their own. Some need dedicated code for a different message format, auth or SDK; many expose an OpenAI-compatible endpoint that only needs a different URL and key. Treating them all alike either duplicates code or hides real differences.

## Decision
- **First-class:** a fundamentally different API or SDK justifies its own class (OpenAI, Anthropic, Google/Vertex, Azure, Ollama, Mistral).
- **Extended:** OpenAI-compatible plus behavior a config cannot express gets a subclass (OpenRouter, Perplexity).
- **Profile:** OpenAI-compatible with a different `base_url` and key is a declarative profile in `profiles.py`, not a class.

## Consequences
- Adding an OpenAI-compatible provider is a few lines of config.
- `profiles.py` and `factory.py` are the source of truth for which provider sits in which tier; any list elsewhere is an example.
