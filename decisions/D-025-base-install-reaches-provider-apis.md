---
id: D-025
title: "The base install is what reaching provider APIs needs"
status: active
supersedes: ["D-015"]
---

# D-025: The base install is what reaching provider APIs needs

## Context
[D-015](D-015-call-provider-apis-directly.md) set the base install to `pydantic` and `httpx`, because every remote provider was reachable over HTTP. Some provider APIs are now served only over a WebSocket: OpenAI retires its `/audio/speech` text-to-speech models on 2027-01-06, and its replacement models are served by the Realtime API ([#365](https://github.com/lfnovo/esperanto/issues/365)). Asking every user of a widely used provider to install an extra for the only way to reach it breaks the promise that switching providers means changing one parameter.

## Decision
Esperanto talks to every remote provider with its own clients and converts requests and responses itself, without provider SDKs. The base install is what talking to provider APIs needs: `pydantic`, `httpx` and `websockets`. Base dependencies are pinned with a lower bound only, so applications can upgrade them. Optional extras exist only for running models locally (`transformers`) or for features few users need (`validation`, `mp3`); a missing extra is reported with a clear error that names it, and with a way to proceed without it where one exists.

## Alternatives considered
- Keep `websockets` in an extra: rejected, after 2027-01-06 OpenAI text-to-speech would need an extra, which breaks the one-parameter switch for one of the most used providers.
- Depend on every provider SDK, or offer SDKs as extras: rejected for the reasons in [D-015](D-015-call-provider-apis-directly.md): large installs, conflicts between SDKs and behaviour Esperanto does not control.

## Consequences
- A transport a provider API requires joins the base install when it is small and has no dependencies of its own; anything heavier is a decision of its own.
- Encoders and other helpers that only some calls need stay in extras, and the call that needs one says which extra to install.
