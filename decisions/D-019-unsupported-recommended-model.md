---
id: D-019
title: "What happens when the class cannot use the recommended default"
status: pending
kind: decision
date: 2026-12-14
refines: ["D-004"]
pairs_with: ["D-005", "D-018"]
governs: ["choose-models"]
origin: ["Team meeting 2026-12-14"]
decided_by: "Gyovana's issue with the decision, scenarios and discarded options."
---

# D-019: What happens when the class cannot use the recommended default

## Context
The recommended OpenAI default needs an API that the current OpenAI class does not support, and OpenRouter and the generic OpenAI-compatible classes inherit from it. Two options are on the table: switch the default automatically, or raise an error that lists alternatives.

## Constraints already decided
- [D-004](D-004-hot-swap-first-defaults.md): freedom to change the default model so typical workloads succeed.
- Avoid a breaking change that forces an early major version.
- The factory is the only surface users touch.

## Options under discussion
- Split the current OpenAI class into a legacy class and a new one.
- Check which subclasses can support the new API before choosing.
