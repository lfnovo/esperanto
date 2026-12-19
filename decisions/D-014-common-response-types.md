---
id: D-014
title: "All providers return Esperanto's common types"
status: active
refines: ["D-001"]
---

# D-014: All providers return Esperanto's common types

## Context
Every provider returns a different response shape. Switching providers with identical code requires the caller to see one shape.

## Decision
Every provider converts its API response into Esperanto's common types (`ChatCompletion`, `RerankResponse`, `TranscriptionResponse`, `AudioResponse`, ...). No provider-specific object crosses the public interface.
