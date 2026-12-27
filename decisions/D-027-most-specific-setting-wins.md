---
id: D-027
title: "The most specific setting wins: call, constructor argument, config, environment, default"
status: active
supersedes: ["D-013"]
---

# D-027: The most specific setting wins: call, constructor argument, config, environment, default

## Context
The same setting can arrive in several ways. [D-013](D-013-configuration-priority.md) put constructor arguments and the config dict in one tier, so providers disagreed on which wins when both are given. Discussed in [#399](https://github.com/lfnovo/esperanto/discussions/399).

## Decision
Each setting resolves on its own, highest first: argument of the call, constructor argument, config dict, environment variable, provider default. The order is the same for every setting, provider and model type.

## Alternatives considered
- Config over arguments: rejected, a shared config would silently override a value written at the call site.
- Raise when both are given: rejected, overriding one key of a shared config is legitimate.

## Consequences
- One config can be reused, with exceptions passed as arguments.
- Providers where config wins today change under [D-023](D-023-deprecate-before-removing.md): a warning first, the new order in 3.0.
