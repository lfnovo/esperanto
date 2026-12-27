---
id: D-013
title: "Configuration priority: arguments, then environment, then provider defaults"
status: superseded
---

# D-013: Configuration priority: arguments, then environment, then provider defaults

## Context
Configuration arrives from several places: arguments, environment variables and provider defaults. Without a fixed order, the same setting can win in one provider and lose in another.

## Decision
Configuration resolves in three tiers, highest first: constructor arguments or config dict, environment variables (`ESPERANTO_*`, `{PROVIDER}_API_KEY`), provider defaults.

## Consequences
- Every provider reads configuration through the same mixins (timeout, SSL).
