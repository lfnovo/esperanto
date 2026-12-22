# Triage rules

Apply the plugin's maturity-ladder preset with the repository's existing policy
in ARCHITECTURE.md and CONTRIBUTING.md. State measures specification maturity,
not priority. Confirm issue mutations according to the configured approval mode.

Where a design choice lives (a decision file, a discussion or a `needs-design`
issue) is set in `.maintainer/README.md`. Triage applies it to issues through the
states below.

## Moving an issue to a discussion

`discussion` is assigned when the issue's open question has nobody going to
implement it yet: a design, interface or scope question, product direction, or
an idea waiting for concrete demand (what `awaiting-demand` used to park). It is
an action, not a label; there is no `discussion` label and none is created in
pre-flight. Apply it in one of two ways:

- no thread on the theme yet: convert the issue with GitHub's
  convert-to-discussion into Ideas, which keeps the author, comments and
  cross-references;
- the theme already has a thread: comment on the issue with a link to it, link
  back from the thread, and close the issue as tracked there.

Remove needs-triage first; other labels stay on the converted or closed issue.
When several issues share a theme, move the canonical one and link the rest from
its thread. Never delete an issue to move it.

Only an open question that blocks implementation moves an issue. A small,
bounded choice inside an otherwise executable issue (a name, a default, how to
split one sub-scope) is settled in the issue or its pull request. When only part
of the scope depends on an open question, that part links to the discussion and
the rest stays in the issue. When someone will implement it but the design is
not settled, the issue stays and gets `needs-design` instead.

## Existing labels

- ready: resolved design, concrete implementation pointers and acceptance criteria.
- needs-triage: intake awaiting maintainer classification; remove when triaged.
- needs-vision: a product direction decision must precede technical design;
  recognized by triage, not assigned by the default preset.
- needs-design: unresolved interface, provider coverage, authentication or scope.
- awaiting-demand: legacy; no longer assigned. An issue that still carries it
  moves to a discussion when next touched, unless someone will now implement it.
  The label itself stays; do not delete it.
- bug, enhancement and documentation classify the work independently of maturity.
- question, duplicate, invalid, wontfix, help wanted, good first issue and codex
  also exist; their presence does not make an issue implementation-ready.
- released: work verified in a published release, not merely merged. It is not a
  maturity state; apply only after publication evidence is available.

The owner authorized creating needs-triage, needs-vision and released during
profile adoption on 2026-09-05; all profile labels now exist on GitHub. An issue
without a maturity label can also be reviewed as intake. Recheck live labels before
later mutations. Unresolved vision questions with nobody to implement them go to
a discussion, stating the missing product decision.

## Ready criteria and design fit

Require a reproducible problem or concrete use case, files/patterns to follow,
acceptance criteria, a known external contract and no unresolved design choices.
For provider additions, check admission first and on its own, by
[D-009](../decisions/D-009-provider-notability-bar.md); a working
OpenAI-compatible endpoint does not admit a provider by itself. The form of an
admitted provider follows the tiers of
[D-007](../decisions/D-007-provider-tiers.md): a profile when it is
OpenAI-compatible and only the base URL and key differ, a subclass when it is
compatible but needs behaviour a profile cannot express, and a first-class class
for a fundamentally different API. When a provider offers both endpoints, use
the OpenAI-compatible one ([D-008](../decisions/D-008-prefer-openai-compatible.md)).
A gap in the generic OpenAI-compatible adapters is not by itself a reason for a
class. An earlier acceptance is not a precedent for the next provider.
For shared features, state supported providers, normalized types, sync/async and
streaming behavior, and explicit handling of unsupported capabilities.

## Close criteria

Verify that work is implemented, duplicated or superseded before recommending
closure; link the evidence or canonical issue. Do not close merely because
implementation cannot be found. An idea parked for demand is not rejected: it
moves to a discussion. For new speculative requests follow the preset's
open-door closure criteria.
Security reports follow SECURITY.md and do not belong in public issue detail.

## Areas

Use factory/model-discovery, common types, shared utilities, and LLM, embedding,
reranker, STT and TTS providers to describe scope. No area-specific assignee map
is declared; do not invent owners. Public comments use English.
