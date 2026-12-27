---
id: D-016
title: "Own the interface instead of wrapping LangChain or LiteLLM"
status: active
refines: ["D-001"]
---

# D-016: Own the interface instead of wrapping LangChain or LiteLLM

## Context
Wrapping an existing multi-provider framework would inherit its interface, its dependencies and its behavior changes, and put async and streaming behind adapter layers.

## Decision
Esperanto implements its providers directly and controls its interface, response types, streaming, tool calling and structured output. Framework integrations (such as LangChain) are adapters out of Esperanto, not foundations under it.

## Alternatives considered
- Wrap LangChain or LiteLLM: rejected, less predictable behavior, heavier dependencies, async through adapters.
