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

## 2026-12-22 — Triage moves open questions to discussions

- Decision: triage can assign `discussion`, an action rather than a label: an
  issue whose open question has nobody to implement it is converted to, or
  linked from, a discussion in Ideas. `awaiting-demand` is no longer assigned;
  issues that carry it move to a discussion when next touched, unless someone
  will now implement them. `needs-design` stays for issues someone will
  implement but whose design is not settled.
- Decision: triage applies D-009 to provider additions; ARCHITECTURE.md and
  CONTRIBUTING.md now state the same bar instead of a lower one for profiles.
- Evidence: proposal by Gyovana Prado in #337, narrowed to the three
  destinations in `.maintainer/README.md` and the decision records from #352.
- Scope: no issue is migrated, relabelled or closed, and no label is deleted.
