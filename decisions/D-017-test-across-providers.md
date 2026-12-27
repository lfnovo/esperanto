---
id: D-017
title: "Every feature is tested across every provider that supports it"
status: active
refines: ["D-001"]
---

# D-017: Every feature is tested across every provider that supports it

## Context
With dozens of provider implementations across five model types, manual testing is impractical, and a feature verified on one provider says nothing about the others.

## Decision
Every provider has unit tests with mocked API responses that check the Esperanto response format. Every feature is tested on every provider that supports it. Tests check the interface, not provider internals.

## Consequences
- Changes to a base class must run the whole suite.
