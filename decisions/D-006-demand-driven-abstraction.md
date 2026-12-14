---
id: D-006
title: "Extend abstractions only on demand"
status: active
kind: principle
date: 2026-05-01
governs: ["esperanto"]
origin: ["Group A.1 design session"]
---

# D-006: Extend abstractions only on demand

## Decision
Extend an abstraction (profile system, base class, parameter surface) only when there is concrete demand, typically two or more provider requests for the same shape.

## Alternatives considered
- Generalize ahead of demand: rejected, abstractions built without demand miss its real shape.

## Consequences
- Pairs with D-010 (promote metadata fields only when 2+ providers share them) and D-012.
