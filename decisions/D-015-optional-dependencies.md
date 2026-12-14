---
id: D-015
title: "Provider SDKs are optional dependencies"
status: active
---

# D-015: Provider SDKs are optional dependencies

## Context
Origin: [ARCHITECTURE.md](../ARCHITECTURE.md).

## Decision
Each provider SDK is an optional extra. The base install stays small, and a missing SDK is handled with a clear `ImportError` message.

## Alternatives considered
- Depend on every SDK: rejected, large installs and dependency conflicts.
