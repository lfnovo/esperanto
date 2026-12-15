# Decisions and feature map (first take)

> **Draft.** First take of the format agreed on 2026-12-14: decisions as markdown in the repository, linked through front matter, plus a feature map in `features.json`. Everything here was extracted from `ARCHITECTURE.md`, `AGENTS.md`, `docs/`, `src/` and the commit history up to 2026-12-01. Names, boundaries and statuses are hypotheses for the team to correct.

## Why

`ARCHITECTURE.md` already holds Esperanto's principles with Why, Scope and Origin. What it cannot do is point a principle at the part of the product it governs, or let a pull request say which decision it follows. These files add the links:

- each decision is one file, with typed links to the decisions it refines;
- `features.json` lists what the product does, each feature linked to the decisions and the code paths behind it. It is the only place where decisions and features are linked.

`ARCHITECTURE.md` stays as the readable narrative. When they disagree, the decision file wins and `ARCHITECTURE.md` is updated in the same PR.

## Decision files

One file per decision: `D-NNN-slug.md`.

```yaml
---
id: D-004
title: "Defaults make provider hot-swap work"
status: active          # active | superseded
refines: ["D-001"]      # parent decision(s): this one narrows them
pairs_with: ["D-006"]   # related, neither refines the other
supersedes: ["D-0NN"]  # the decision(s) this one replaces
---
```

Body: **Context** (with links to the issues or PRs behind it when the decision predates its file), **Decision** (written as a rule someone can follow), **Alternatives considered**, **Consequences**. Half a page.

Rules:

1. **One layer for now.** No split into strategy, architecture and product. A principle is just a decision at the top of a `refines` chain; that is derived from the graph, not stored.
2. **Git keeps the when and the where.** No `date` or `origin` field: the commit that adds the file says when the decision was made and which PR made it.
3. **Immutable once active.** Changing your mind is a new file that lists the old one in `supersedes`; the only edit the old file takes is `status: superseded`.
4. **Written in the PR that makes the choice**, while the context is loaded.
5. **Links point back, never forward.** A decision links only to decisions that already exist: the newer one carries the link (`refines`, `pairs_with`, `supersedes`) and the older file is never edited to point at it. The reverse view ("refined by", "superseded by") is derived by tooling, so a link cannot go stale on one side.
6. **Mentions are links.** A decision named in a body is a relative markdown link to its file, e.g. `[D-002](D-002-graceful-degradation.md)`.
7. **One direction between decisions and features.** The link lives only in `features.json` (`governed_by`); a decision file never lists features. Decisions are immutable and features get renamed and split, so the link belongs on the side that changes. The PR that adds a decision updates `features.json` in the same PR; "which features does D-NNN govern" is derived by tooling.
8. **No hand-kept index.** A list of decisions is generated, never maintained by hand.

Statuses:

| Status | Meaning |
|---|---|
| `active` | In force. Code must follow it. |
| `superseded` | Replaced; the replacement points back to it through `supersedes`. |

Something deliberately not built is an `active` decision whose rule is "we do not do X".

## Open decisions live in issues

This folder holds only what has been decided. A decision still open is a conversation, so it lives in an issue labeled `needs-design` (or a discussion while it is still exploration), with the question, the evidence, the options and the decisions it would refine. The PR that settles it adds the file here and links it from `features.json`.

An agent or contributor whose change touches the subject of an open `needs-design` issue stops and asks instead of deciding it in the PR.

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

- **Retired default models are jurisprudence that never became a principle.** Seven fixes replaced a retired default model (#186, #198, #245, #272, #274, #307, #310). The question of making it a rule with a check is open in #353.
- **`to_langchain()` dropping configuration happened three times** (#290, #308, #311). It is recorded as an edge (`framework-integrations` depends on `configure-connection`), and could become a decision too.
- **The provider lists in `ARCHITECTURE.md` drift.** The profile tier lists DeepSeek, xAI, DashScope and MiniMax; `profiles.py` also has SiliconFlow, Novita, Z.ai, PPQ and oMLX. "Extended Providers" appears twice. [D-007](D-007-provider-tiers.md) treats the lists as examples and the code as the source of truth.
- **The OpenAI class and the recommended default** (raised on 2026-12-14) is an open decision; it goes to its own issue with scenarios and discarded options.

## Questions for the team

1. Do the eight top features match how you would explain Esperanto on one page?
2. Is "Configure the connection" a feature or a component?
3. Should [D-017](D-017-test-across-providers.md) (test across providers) and [D-006](D-006-demand-driven-abstraction.md) live with product decisions, or as process principles apart?
4. Should repeated `to_langchain()` fixes become a decision?
5. Where should the generated index of decisions live: a section of `ARCHITECTURE.md`, or a generated `decisions/INDEX.md`?
