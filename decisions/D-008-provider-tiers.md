---
id: D-008
title: "Providers come in three tiers"
status: active
kind: decision
date: 2026-05-01
refines: ["D-001"]
governs: ["choose-models"]
origin: ["ARCHITECTURE.md"]
---

# D-008: Providers come in three tiers

## Decision
- **First-class:** a fundamentally different API or SDK justifies its own class (OpenAI, Anthropic, Google/Vertex, Azure, Ollama, Mistral).
- **Extended:** OpenAI-compatible plus behavior a config cannot express gets a subclass (OpenRouter, Perplexity).
- **Profile:** OpenAI-compatible with a different `base_url` and key is a declarative profile in `profiles.py`, not a class.

## Consequences
- Adding an OpenAI-compatible provider is a few lines of config.
- The provider lists in ARCHITECTURE.md are examples; `profiles.py` and `factory.py` are the source of truth.
