# Decisions and feature map


## Why

`ARCHITECTURE.md` shows how the pieces fit today. These files hold the reasons, point each one at the part of the product it governs, and let a pull request say which decision it follows:

- each decision is one file, with typed links to the decisions it refines;
- `features.json` lists what the product does, each feature linked to the decisions and the code paths behind it. It is the only place where decisions and features are linked.

This folder records how Esperanto behaves. How the repository is maintained (releases, labels, the package gate) is recorded in [`.maintainer/decisions.md`](../.maintainer/decisions.md).

An active decision wins over every other document. When they disagree, the other document is fixed in the same PR.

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
3. **Immutable once active.** Changing your mind is a new file that lists the old one in `supersedes`; the only edit the old file takes is `status: superseded`. When the choice stays and only its wording changes, edit the file in place and declare it with an `Amends: D-NNN` line in the commit message and in the PR.
4. **Written in the PR that makes the choice**, while the context is loaded.
5. **Links point back, never forward.** A decision links only to decisions that already exist: the newer one carries the link (`refines`, `pairs_with`, `supersedes`) and the older file is never edited to point at it. The reverse view ("refined by", "superseded by") is derived by tooling ([`INDEX.md`](INDEX.md)), so a link cannot go stale on one side.
6. **Mentions are links.** A decision named in a body is a relative markdown link to its file, e.g. `[D-002](D-002-graceful-degradation.md)`.
7. **One direction between decisions and features.** The link lives only in `features.json` (`governed_by`); a decision file never lists features. Decisions are immutable and features get renamed and split, so the link belongs on the side that changes. The PR that adds a decision updates `features.json` in the same PR; "which features does D-NNN govern" is derived by tooling ([`INDEX.md`](INDEX.md)).
8. **Evergreen.** A decision file states the problem, the rule and its reasons, and stays true as long as the decision is active. It does not mention meetings, sessions, review threads or the current state of the code; public issues may be linked as evidence.
9. **No hand-kept index.** The list of decisions is generated into [`decisions/INDEX.md`](INDEX.md) by `python3 scripts/decisions.py index`, never maintained by hand, so `ARCHITECTURE.md` stays about architecture. The PR that adds or changes a decision, or a feature's `governed_by`, regenerates it; CI fails on a stale index.

Statuses:

| Status | Meaning |
|---|---|
| `active` | In force. Code must follow it. |
| `superseded` | Replaced; the replacement points back to it through `supersedes`. |

Something deliberately not built is an `active` decision whose rule is "we do not do X".

## Where an open decision lives

This folder holds only what has been decided. Where everything else goes (a discussion while the question is open, a `needs-design` issue once someone will implement it) is set in [`.maintainer/README.md`](../.maintainer/README.md). The PR that settles a decision adds its file here and links it from `features.json`.

An agent or contributor whose change touches an open design question stops and asks instead of deciding it in the PR.

## Feature map: `features.json`

- `root`: the product, the decisions that govern everything, and the shared code every feature relies on (connection, timeouts, SSL).
- `features`: a tree (`parent`), each with a `purpose` written from the user's side, the decisions it is `governed_by` beyond what it inherits, the `paths` where its code starts and its `docs`.
- `edges`: typed lateral links (`spans`, `depends_on`, `shares_component`) with a `why`.

A feature inherits every decision that governs its ancestors. `paths` say where to start reading, not which files a feature owns: a feature can cross many files and a file can serve many features, so a file outside every `paths` is not by itself a problem.

### Feature or decision?

Ask how you would notice it was lost. A feature would disappear from the list of things Esperanto does; a decision would break only in a concrete case. "Generate embeddings" is a feature; "large inputs are split into batches the provider accepts" is a sub-feature of it; "every response has the same shape" is a decision.

## How a PR uses this

The PR description lists the decisions it touches:

- **follows** D-NNN: link it; a reviewer (or agent) checks that it really does;
- **contradicts** D-NNN: blocked until the decision changes first, in a file of its own;
- **new**: a choice no decision covers. A person decides: revert, note it, or write a decision.
