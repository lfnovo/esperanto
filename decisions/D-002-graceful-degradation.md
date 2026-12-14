---
id: D-002
title: "Graceful degradation raises a clear error"
status: active
kind: principle
date: 2026-05-01
refines: ["D-001"]
governs: ["chat", "embeddings", "reranking", "speech-to-text", "text-to-speech"]
origin: ["ARCHITECTURE.md"]
---

# D-002: Graceful degradation raises a clear error

## Context
Some providers genuinely cannot support a feature.

## Decision
When a provider cannot honor a feature, raise a clear error. Never ignore it silently and never return something that looks like a result but is not.

## Alternatives considered
- Silently skip the unsupported parameter: rejected, the user believes it ran.

## Consequences
- Refined by D-003 (quirks are not unsupported features) and D-011 (unsupported response fields stay `None`).
