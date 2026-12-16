---
id: D-009
title: "Provider notability bar"
status: active
refines: ["D-007"]
---

# D-009: Provider notability bar

## Context
A uniform interface over many providers attracts requests to add providers mainly for visibility. Each provider adds maintenance, and a provider list that includes every endpoint stops being trustworthy.

## Decision
A new provider is accepted when it meets all four of these, checked the same way by any maintainer:

1. it is already supported by other major libraries;
2. it has public evidence of adoption beyond whoever requests it, such as published customers, a sizable community, or a listing on major model aggregators;
3. whoever requests it commits to maintaining the code;
4. it has public documentation.

A commitment to maintain the code (point 3) never makes up for points 1 and 2: Esperanto does not add small or unknown services, whoever offers to maintain them.

The bar scales with maintenance cost: a profile needs the four points, a first-class class also needs an API that a profile cannot express. When a point is not obvious, open a discussion with the evidence before implementing.

## Alternatives considered
- Accept every working endpoint: rejected, the provider list would become a directory of backlinks.
- "Demonstrable adoption" alone: rejected, it depends on who is judging.
