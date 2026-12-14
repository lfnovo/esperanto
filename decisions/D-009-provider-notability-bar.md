---
id: D-009
title: "Provider notability bar"
status: active
kind: decision
date: 2026-07-14
refines: ["D-007"]
governs: ["choose-models"]
origin: ["PR review pattern (vanity provider PRs)"]
---

# D-009: Provider notability bar

## Decision
Accept providers that are real, operating services with a public API and demonstrable adoption. The bar scales with maintenance cost: low for profiles, higher for first-class classes. When legitimacy is not obvious, open an issue with evidence before implementing.

## Alternatives considered
- Accept every working endpoint: rejected, the provider list would become a directory of backlinks.
