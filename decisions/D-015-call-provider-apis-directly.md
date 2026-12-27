---
id: D-015
title: "Call provider APIs directly, without their SDKs"
status: superseded
---

# D-015: Call provider APIs directly, without their SDKs

## Context
Each provider ships its own SDK. Depending on them makes the base install heavy, invites version conflicts between SDKs that most users never call, and puts the timing of Esperanto's behaviour (timeouts, retries, streaming, async) in someone else's hands.

## Decision
Esperanto talks to every remote provider over HTTP with its own client (`httpx`), and converts requests and responses itself. The base install is only what that needs (`pydantic` and `httpx`). Optional extras exist only for what cannot be reached over HTTP or is needed by few users, such as running models locally (`transformers`) or validating schemas (`validation`); a missing extra is reported with a clear `ImportError` message.

## Alternatives considered
- Depend on every provider SDK: rejected, large installs, dependency conflicts and behaviour Esperanto does not control.
- Provider SDKs as optional extras: rejected, it keeps the conflicts for anyone who installs two providers and still splits behaviour across SDKs.
