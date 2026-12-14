---
id: D-004
title: "Defaults make provider hot-swap work"
status: active
kind: principle
date: 2026-05-01
refines: ["D-001"]
governs: ["choose-models", "configure-connection"]
origin: ["#107", "#101"]
---

# D-004: Defaults make provider hot-swap work

## Context
A provider's native default can break the parity promise (e.g. Ollama's 2048 `num_ctx` failing chats that worked on cloud providers).

## Decision
Esperanto picks runtime defaults that make typical workloads succeed after a provider swap, even when that overrides the provider's own default. Users can always override via config or per call.

## Alternatives considered
- Mirror each provider's native defaults: rejected, swapping providers would break user code.

## Consequences
- Refined by D-005 (no default beats a wrong one) and by the pending D-018 (the default model must still exist).
