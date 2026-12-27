---
id: D-020
title: "What Esperanto does not do"
status: active
refines: ["D-016"]
---

# D-020: What Esperanto does not do

## Context
Requests outside the library's scope keep arriving. Writing the non-goals down lets them be declined by pointing at a decision instead of re-arguing each one.

## Decision
Esperanto is a uniform interface to AI models. It does not:

- orchestrate agents or chains;
- manage prompts or templates;
- choose or route between models on the caller's behalf.

These belong to the caller or to frameworks that sit on top of Esperanto.

## Alternatives considered
- Grow into an agent framework: rejected, it competes with the frameworks Esperanto adapts to ([D-016](D-016-own-the-interface.md)) and widens what every provider must support.

## Consequences
- A request in one of these areas is declined with a link to this file, or reframed as a change to the interface.
