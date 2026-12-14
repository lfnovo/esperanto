---
id: D-001
title: "Provider parity"
status: active
kind: principle
date: 2026-05-01
governs: ["esperanto"]
origin: ["ARCHITECTURE.md"]
---

# D-001: Provider parity

## Context
Esperanto's whole value proposition is one interface for many AI providers. A user switches providers by changing one parameter and nothing else.

## Decision
Every public capability behaves the same way across all providers that support it. A feature that only one provider can serve does not enter the public interface without a cross-provider design discussed first in an issue. Interface consistency wins over feature count: ship later with full support rather than early with partial support.

## Alternatives considered
- Expose each provider's full surface (more features, no portability): rejected, it is what the raw SDKs already offer.
- Ship features as soon as one provider supports them: rejected, partial implementations break the promise.

## Consequences
- Every other decision in this folder refines or serves this one.
- A feature that works on OpenAI and breaks on Anthropic is a bug, not a partial implementation (D-017).
