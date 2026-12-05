# Maintenance decisions

Append-only record of maintainer decisions. For each entry record the date,
candidate or issue, decision, reasoning and evidence. No release decision has
been made by this profile bootstrap.

## 2026-09-05 — Adopt oss-maintainer

- Decision: apply the pypi-library profile; make tag is the current official
  publication path, confirmed by the maintainer.
- Decision: defer the clean-room package gate to issue #279. Keep release
  configuration incomplete until implemented; no gate waiver was requested.
- Decision: enable GitHub Discussions and record the live category IDs; use the
  plugin's pull graduation and answer/landed-work close policies.
- Decision: create the missing needs-triage, needs-vision and released labels.
- Decision: omit the application smoke capability because Esperanto is a library.
- Evidence: explicit maintainer approval in the adoption session; Makefile and
  .github/workflows/publish.yml; verified GitHub settings, categories and labels;
  https://github.com/lfnovo/esperanto/issues/279.
- This authorizes profile adoption and repository setup, not a release publication.

## 2026-09-05 — Implement the package gate for 2.27.0

- Decision: implement issue #279 now and make `make package-check` the mandatory
  clean-room artifact gate for the 2.27.0 release.
- Decision: the gate verifies fresh wheel and sdist builds, isolated bare
  installs, a wheel rebuilt from the sdist, every declared optional extra and
  SHA-256 artifact identities.
- Evidence: explicit maintainer approval during the 2.27.0 release session and
  local execution of `make package-check` on Python 3.13.11.
- This decision configures the gate; it does not authorize merging or publishing.

## 2026-12-04 — Discussions for decisions, Issues for execution

- Decision: needs-design and awaiting-demand stop being Issue states. Decision,
  design and demand questions continue in Discussions (Ideas, one thread per
  theme); Issues hold executable work and pull requests hold review. Triage
  assigns ready, discussion or close; discussion is applied by converting or
  linking the issue to a Discussion, not by a label. The legacy labels stay and
  are not deleted. Small decisions inside an executable issue do not force a
  migration.
- Decision: provider requests answer admission and technical form separately.
  The OpenAI-compatible profile is the default form; a native class is
  exceptional, decided case by case, and needs evidence that the provider
  itself is widely used. Profile admission follows the demonstrated-adoption
  criteria of CONTRIBUTING.md; aligning the lower bar stated in the
  ARCHITECTURE.md notability section is left to the maintainer. Eden AI (#264)
  is not a general precedent for other aggregators.
- Reasoning: Issues held undecided design and demand questions next to
  executable work, so the queue no longer showed what could be picked up, and
  the legacy labels marked waiting rather than a place to decide. Provider
  requests were being judged by API compatibility or by similarity to earlier
  acceptances, mixing whether to ship a provider with how to implement it.
- Evidence: maintainer decision in the 2026-12-04 maintenance organization
  session; `.maintainer/triage.md` and `[triage]` in `profile.toml`.
- Scope: this changes the triage policy (where work lives and the states triage
  assigns) and the provider-addition policy. It does not migrate issues, edit
  labels, admit or reject any pending provider, change library code, or
  authorize a merge or release.
