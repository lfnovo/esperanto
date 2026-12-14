---
id: D-015
title: "Provider SDKs are optional dependencies"
status: active
kind: decision
governs: ["esperanto"]
origin: ["ARCHITECTURE.md"]
---

# D-015: Provider SDKs are optional dependencies

## Decision
Each provider SDK is an optional extra. The base install stays small, and a missing SDK is handled with a clear `ImportError` message.

## Alternatives considered
- Depend on every SDK: rejected, large installs and dependency conflicts.
