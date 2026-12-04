# Triage rules

Apply the plugin's maturity-ladder preset, with the assignable states replaced
as below, and the repository's existing policy in ARCHITECTURE.md and
CONTRIBUTING.md. State measures specification maturity, not priority. Confirm
issue mutations according to the configured approval mode.

## Where work lives

- Issues are for execution: a bug or change someone can pick up and implement.
- Discussions are for decisions and demand: open design, interface or scope
  questions, product direction, and ideas waiting for concrete demand. Use the
  Ideas category, one thread per theme; reuse an existing thread before opening
  a new one.
- Pull requests are for review of a concrete implementation.

An issue whose open question is a decision moves to Discussions instead of
waiting in the Issue queue. Prefer GitHub's convert-to-discussion, which keeps
the author, comments and cross-references. When several issues share one theme,
convert the canonical one and link the others from it; keep in an issue any part
that is already executable. Never delete an issue to move it.

## States triage assigns

- ready: resolved design, concrete implementation pointers and acceptance criteria.
- discussion: a decision, design or demand question; the issue moves to the
  theme's Discussion, as above, and the thread names the open questions.
- close: implemented, duplicated or superseded (see close criteria).

## Existing labels

- needs-triage: intake awaiting maintainer classification; remove when triaged.
- needs-design and awaiting-demand: legacy maturity labels, no longer assigned.
  Issues that still carry them are reclassified to ready, discussion or close
  when next touched; the labels themselves stay. Do not delete them globally.
- needs-vision: a product direction decision must precede technical design;
  recognized by triage, not assigned. Such questions go to a Discussion.
- bug, enhancement and documentation classify the work independently of maturity.
- question, duplicate, invalid, wontfix, help wanted, good first issue and codex
  also exist; their presence does not make an issue implementation-ready.
- released: work verified in a published release, not merely merged. It is not a
  maturity state; apply only after publication evidence is available.

The owner authorized creating needs-triage, needs-vision and released during
profile adoption on 2026-09-05; all profile labels now exist on GitHub. An issue
without a maturity label can also be reviewed as intake. Recheck live labels before
later mutations.

## Ready criteria and design fit

Require a reproducible problem or concrete use case, files/patterns to follow,
acceptance criteria, a known external contract and no unresolved design choices.
For shared features, state supported providers, normalized types, sync/async and
streaming behavior, and explicit handling of unsupported capabilities.

## Provider additions

- The OpenAI-compatible profile is the default path: when a provider's endpoint
  works through `OpenAICompatibleProfile` for the requested modalities, the
  answer is a profile, following CONTRIBUTING.md and the notability bar in
  ARCHITECTURE.md.
- A native provider class is the exception, decided case by case: only when the
  profile cannot cover a capability many users need (a different API shape or
  required behavior the profile lacks), with that evidence in the issue.
- An accepted profile is not a precedent for the next one. Eden AI (#264) was
  accepted on its own evidence; each new aggregator or gateway is evaluated on
  its own (verified endpoint, adoption, modalities, overlap with existing
  profiles), not by similarity to an earlier acceptance.
- Gaps of the generic OpenAI-compatible adapters (voice discovery, response
  formats, extra parameters) are recorded as gaps; by themselves they do not
  justify a native class.

## Close criteria

Verify that work is implemented, duplicated or superseded before recommending
closure; link the evidence or canonical issue. Do not close merely because
implementation cannot be found. An idea parked for demand is not rejected: it
continues in its Discussion, linked from the issue. For new speculative requests
follow the preset's open-door closure criteria.
Security reports follow SECURITY.md and do not belong in public issue detail.

## Areas

Use factory/model-discovery, common types, shared utilities, and LLM, embedding,
reranker, STT and TTS providers to describe scope. No area-specific assignee map
is declared; do not invent owners. Public comments use English.
