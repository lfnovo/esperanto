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

Only an open question that blocks implementation moves an issue. A small,
bounded decision inside an otherwise executable issue (a name, a default, how
to split one sub-scope) is settled in the issue or its pull request and does
not force a migration. Issues retained for execution keep this exception: when
only part of the scope depends on an open design, that part links to the
Discussion and the rest stays ready.

## States triage assigns

- ready: resolved design, concrete implementation pointers and acceptance criteria.
- discussion: a decision, design or demand question; the issue moves to the
  theme's Discussion, as above, and the thread names the open questions.
- close: implemented, duplicated or superseded (see close criteria).

`ready` is applied as a label. `discussion` is an action, not a label: there
is no `discussion` label and none is mapped in `[labels]`, so do not create
one in pre-flight and do not use the generic add-label recipe for this
outcome. Applying it means either converting the issue with GitHub's
convert-to-discussion (Ideas category), or, when the theme already has a
thread, commenting on the issue with a link to that thread, adding a link
back from the thread, and closing the issue as tracked there. Remove
needs-triage before converting or closing; legacy labels stay on the converted
or closed issue. `close` uses the open-door close recipe.

### Example verdict (dry run, nothing written)

```text
Issue:     #NNN "Design: one content type for image input across chat,
           embedding and reranking"
Labels:    needs-design (legacy)
Premises:  no shared image type in src/esperanto/common_types; PR #191
           prototypes chat-only passthrough; no Ideas thread on the theme.
Verdict:   discussion — the open question is the interface, not the code.
Action:    convert to Discussion (Ideas); no label added; the legacy label
           stays on the issue. The executable DashScope text embedding
           stays in its own ready issue and links to the thread for the
           multimodal part.
Writes:    none until the maintainer confirms this verdict.
```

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

A provider request answers two separate questions, in this order. Record both
answers in the verdict; a yes to one never implies the other.

1. Admission: should Esperanto ship this provider at all? This depends on
   the provider, not on the code path.
2. Technical form: if admitted, profile or native class? This depends on the
   API, not on popularity.

Admission:

- Profiles follow CONTRIBUTING.md (Acceptance Criteria): a real, operating
  service with a public API and demonstrated adoption (public docs, an active
  pricing page, presence in benchmarks or rankings). A working
  OpenAI-compatible endpoint is necessary, not sufficient: compatibility alone
  neither admits nor rejects a provider.
- The Provider Notability Bar in ARCHITECTURE.md says a working public
  endpoint from a real company "is enough" for profiles, while its own header
  and CONTRIBUTING.md require demonstrable adoption. Until the maintainer
  aligns the two documents, triage applies the stricter CONTRIBUTING.md
  reading, so no adopted requirement is silently weakened, and names the
  discrepancy in the verdict when it decides the case.
- A native class requires evidence that the provider itself is widely used,
  in the issue: real usage of that provider, not only that many users need the
  capability it offers. A new SDK dependency must also meet the CONTRIBUTING.md
  download threshold.
- When a provider is not admitted, point the requester to
  `AIFactory.register_openai_compatible_profile()` at runtime; CONTRIBUTING.md
  presents that as a supported path, not a rejection of their use case.

Technical form:

- The OpenAI-compatible profile is the default path: when the endpoint works
  through `OpenAICompatibleProfile` for the requested modalities, the form is a
  profile.
- A native provider class is the exception, decided case by case: only when the
  profile cannot cover a required capability (a different API shape or required
  behavior the profile lacks), with that evidence in the issue, and only for a
  provider that passed the native admission bar above.
- An accepted profile is not a precedent for the next one. Eden AI (#264) was
  accepted on its own evidence; each new aggregator or gateway is evaluated on
  its own (verified endpoint, adoption, modalities, overlap with existing
  profiles), not by similarity to an earlier acceptance.
- Gaps of the generic OpenAI-compatible adapters (voice discovery, response
  formats, extra parameters) are recorded as gaps; by themselves they do not
  justify a native class. A change to a generic adapter is decided in its own
  issue, separately from admitting the provider that motivated it.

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
