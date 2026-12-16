---
id: D-012
title: "Capabilities are declared opt-in"
status: active
refines: ["D-001"]
pairs_with: ["D-006"]
---

# D-012: Capabilities are declared opt-in

## Context
A declarative mechanism that applies to every modality starts lying: extending profiles to embeddings would have made providers advertise embedding support they do not have. Hybrid providers (a profile for language, a dedicated class for speech) also need a way to declare only what the profile covers.

Origin: [#230](https://github.com/lfnovo/esperanto/issues/230).

## Decision
Declarative provider config (profiles) declares explicitly which modalities it supports, defaulting to the narrowest useful set. When a declaration shadows a first-class class for the same name and modality, the declaration wins and registration emits a warning.

## Alternatives considered
- Apply a profile to every modality the mechanism can reach: rejected, providers would advertise capabilities they do not have.
