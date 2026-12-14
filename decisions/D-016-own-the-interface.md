---
id: D-016
title: "Own the interface instead of wrapping LangChain or LiteLLM"
status: active
kind: decision
refines: ["D-001"]
governs: ["esperanto", "framework-integrations"]
origin: ["ARCHITECTURE.md"]
---

# D-016: Own the interface instead of wrapping LangChain or LiteLLM

## Decision
Esperanto implements its providers directly and controls its interface, response types, streaming, tool calling and structured output. Framework integrations (LangChain today) are adapters out of Esperanto, not foundations under it.

## Alternatives considered
- Wrap LangChain or LiteLLM: rejected, less predictable behavior, heavier dependencies, async through adapters.
