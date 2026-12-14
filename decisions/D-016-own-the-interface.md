---
id: D-016
title: "Own the interface instead of wrapping LangChain or LiteLLM"
status: active
refines: ["D-001"]
---

# D-016: Own the interface instead of wrapping LangChain or LiteLLM

## Context
Origin: [ARCHITECTURE.md](../ARCHITECTURE.md).

## Decision
Esperanto implements its providers directly and controls its interface, response types, streaming, tool calling and structured output. Framework integrations (LangChain today) are adapters out of Esperanto, not foundations under it.

## Alternatives considered
- Wrap LangChain or LiteLLM: rejected, less predictable behavior, heavier dependencies, async through adapters.
