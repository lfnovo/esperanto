---
id: D-013
title: "Configuration priority: arguments, then environment, then provider defaults"
status: active
kind: decision
governs: ["configure-connection"]
origin: ["ARCHITECTURE.md"]
---

# D-013: Configuration priority: arguments, then environment, then provider defaults

## Decision
Configuration resolves in three tiers, highest first: constructor arguments or config dict, environment variables (`ESPERANTO_*`, `{PROVIDER}_API_KEY`), provider defaults.

## Consequences
- Every provider reads configuration through the same mixins (timeout, SSL).
