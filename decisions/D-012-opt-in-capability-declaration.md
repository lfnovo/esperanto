---
id: D-012
title: "Capabilities are declared opt-in"
status: active
kind: decision
date: 2026-07-17
refines: ["D-001"]
pairs_with: ["D-006"]
governs: ["choose-models"]
origin: ["#230"]
---

# D-012: Capabilities are declared opt-in

## Decision
Declarative provider config (profiles) declares explicitly which modalities it supports, defaulting to the narrowest useful set. When a declaration shadows a first-class class for the same name and modality, the declaration wins and registration emits a warning.

## Alternatives considered
- Apply a profile to every modality the mechanism can reach: rejected, providers would advertise capabilities they do not have.
