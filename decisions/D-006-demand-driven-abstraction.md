---
id: D-006
title: "Extend abstractions only on demand"
status: active
---

# D-006: Extend abstractions only on demand

## Context
An abstraction built from a single case is a guess about the shape of the next one, and it usually misses. Once public, a wrong abstraction is a contract that is costly to change; a late one costs only the wait.

## Decision
Extend an abstraction (profile system, base class, parameter surface) only when there is concrete demand, two or more provider requests for the same shape.

## Alternatives considered
- Generalize ahead of demand: rejected, abstractions built without demand miss its real shape.

## Consequences
- New abstractions arrive late but shaped by real requests; until then, provider-specific data travels through escape hatches.
