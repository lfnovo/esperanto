# Decisions and feature map (first take)

> **Draft.** First take of the format agreed on 2026-12-14: decisions as markdown in the repository, linked through front matter, plus a feature map in `features.json`. Everything here was extracted from `ARCHITECTURE.md`, `AGENTS.md`, `docs/`, `src/` and the commit history up to 2026-12-01. Names, boundaries and statuses are hypotheses for the team to correct.

## Why

`ARCHITECTURE.md` already holds Esperanto's principles with Why, Scope and Origin. What it cannot do is point a principle at the part of the product it governs, or let a pull request say which decision it follows. These files add the links:

- each decision is one file, with typed links to the decisions it refines and the features it governs;
- `features.json` lists what the product does, each feature linked to the decisions and the code paths behind it.

`ARCHITECTURE.md` stays as the readable narrative. When they disagree, the decision file wins and `ARCHITECTURE.md` is updated in the same PR.

## Decision files

One file per decision: `D-NNN-slug.md`.

```yaml
---
id: D-004
title: "Defaults make provider hot-swap work"
status: active          # active | superseded | pending | reserved
kind: principle         # principle (wide reach) | decision
date: 2026-05-01
refines: ["D-001"]      # parent decision(s): this one narrows them
pairs_with: ["D-006"]   # related, neither refines the other
governs: ["choose-models"]   # feature ids from features.json
origin: ["#107", "#101"]     # issues or PRs it came from
decided_by: "..."       # pending only: what will settle it
superseded_by: "D-0NN"  # superseded only
---
```

Body: **Context**, **Decision** (written as a rule someone can follow), **Alternatives considered**, **Consequences**. Half a page.

Rules:

1. **One layer for now.** No split into strategy, architecture and product. A principle is just a decision with wide reach, at the top of a `refines` chain.
2. **Immutable once active.** Changing your mind is a new file that supersedes the old one; the old one gets `status: superseded` and `superseded_by`.
3. **Written in the PR that makes the choice**, while the context is loaded.
4. **No hand-kept index.** A list of decisions is generated, never maintained by hand.

Statuses:

| Status | Meaning |
|---|---|
| `active` | In force. Code must follow it. |
| `superseded` | Replaced; points to its replacement. |
| `pending` | Open, with a known way to settle it (`decided_by`). |
| `reserved` | Deliberately not built. No PR fills it without a decision first. |

## Feature map: `features.json`

- `root`: the product and the principles that govern everything.
- `features`: a tree (`parent`), each with a `purpose` written from the user's side, the decisions it is `governed_by` beyond what it inherits, the `paths` that implement it and its `docs`.
- `edges`: typed lateral links (`spans`, `depends_on`, `shares_component`) with a `why`.

A feature inherits every decision that governs its ancestors. Code that falls under no feature's `paths` is a signal: either a feature is missing or the code is.

## How a PR uses this

The PR description lists the decisions it touches:

- **follows** D-NNN: link it; a reviewer (or agent) checks that it really does;
- **contradicts** D-NNN: blocked until the decision changes first, in a file of its own;
- **new**: a choice no decision covers. A person decides: revert, note it, or write a decision.

## What this first take found

- **D-018 is jurisprudence that never became a principle.** Seven fixes replaced a retired default model (#186, #198, #245, #272, #274, #307, #310). It is marked `pending` until the team decides whether it becomes a rule with a release-time check.
- **`to_langchain()` dropping configuration happened three times** (#290, #308, #311). It is recorded as an edge (`framework-integrations` depends on `configure-connection`), and could become a decision too.
- **The provider lists in `ARCHITECTURE.md` drift.** The profile tier lists DeepSeek, xAI, DashScope and MiniMax; `profiles.py` also has SiliconFlow, Novita, Z.ai, PPQ and oMLX. "Extended Providers" appears twice. D-008 treats the lists as examples and the code as the source of truth.
- **D-019 is the open question from 2026-12-14** about the OpenAI class and the recommended default; it waits for the issue with scenarios and discarded options.

## Questions for the team

1. Do the eight top features match how you would explain Esperanto on one page?
2. Is "Configure the connection" a feature or a component?
3. Should D-017 (test across providers) and D-006 live with product decisions, or as process principles apart?
4. Should repeated `to_langchain()` fixes become a decision?
5. Where should the generated index of decisions live: a section of `ARCHITECTURE.md`, or a generated `decisions/INDEX.md`?
