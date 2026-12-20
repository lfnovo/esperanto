---
id: D-008
title: "Prefer the OpenAI-compatible endpoint"
status: active
refines: ["D-007"]
---

# D-008: Prefer the OpenAI-compatible endpoint

## Context
OpenAI-compatible is the de-facto standard. Integrating natively when a compatible endpoint exists creates a second code path and more maintenance, with no parity benefit.

Origin: [#104](https://github.com/lfnovo/esperanto/issues/104).

## Decision
When a provider offers both an OpenAI-compatible and a native endpoint, integrate through the OpenAI-compatible one. Native integrations are reserved for providers without a compatible endpoint.

## Alternatives considered
- Native integration for richer features: rejected unless a real need appears; then a dedicated subclass can be added.

## Consequences
- Most new providers are profiles, not classes ([D-007](D-007-provider-tiers.md)).
