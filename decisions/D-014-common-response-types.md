---
id: D-014
title: "All providers return Esperanto's common types"
status: active
refines: ["D-001"]
---

# D-014: All providers return Esperanto's common types

## Context
Origin: [ARCHITECTURE.md](../ARCHITECTURE.md).

## Decision
Every provider converts its API response into Esperanto's common types (`ChatCompletion`, `RerankResponse`, `TranscriptionResponse`, `AudioResponse`, ...). No provider-specific object crosses the public interface.
