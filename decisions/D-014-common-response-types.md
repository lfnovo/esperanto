---
id: D-014
title: "All providers return Esperanto's common types"
status: active
kind: decision
refines: ["D-001"]
governs: ["chat", "embeddings", "reranking", "speech-to-text", "text-to-speech"]
origin: ["ARCHITECTURE.md"]
---

# D-014: All providers return Esperanto's common types

## Decision
Every provider converts its API response into Esperanto's common types (`ChatCompletion`, `RerankResponse`, `TranscriptionResponse`, `AudioResponse`, ...). No provider-specific object crosses the public interface.
