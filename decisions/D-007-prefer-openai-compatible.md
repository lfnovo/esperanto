---
id: D-007
title: "Prefer the OpenAI-compatible endpoint"
status: active
kind: decision
date: 2026-05-01
refines: ["D-008"]
governs: ["choose-models"]
origin: ["#104"]
---

# D-007: Prefer the OpenAI-compatible endpoint

## Decision
When a provider offers both an OpenAI-compatible and a native endpoint, integrate through the OpenAI-compatible one. Native integrations are reserved for providers without a compatible endpoint.

## Alternatives considered
- Native integration for richer features: rejected unless a real need appears; then a dedicated subclass can be added.

## Consequences
- Most new providers are profiles, not classes (D-008).
