# Esperanto maintainer profile

Configuration for the oss-maintainer plugin, schema v1. This directory records
repository policy and maintenance context; it is not a list of maintainers.

| File | Purpose |
|---|---|
| `profile.toml` | Commands, release gates, labels and communication settings |
| `PROFILE.md` | Ownership, public tone and private material |
| `gotchas.md` | Fragile areas and release pitfalls |
| `triage.md` | Project-specific maturity and close criteria |
| `release/runbook.md` | Release sequence and distribution boundary |
| `release/test-matrix.md` | Automated, future and manual verification |
| `release/paid-tests.md` | Credentials and steps for the tests that call paid APIs |
| `decisions.md` | Append-only maintenance decisions |
| `profile.local.toml` | Ignored machine-specific preferences |
| `state/` | Ignored run records and evidence |

Commands remain canonical in `AGENTS.md` and `Makefile`; how work enters and
leaves is in `CONTRIBUTING.md`, what a change reaches in `ARCHITECTURE.md`, and
what blocks a merge in `REVIEW.md`.

Review, triage, Discussions and release are configured. The owner confirmed
`make tag` as the release trigger. `make package-check` is the canonical
clean-room package gate implemented by
[issue #279](https://github.com/lfnovo/esperanto/issues/279).
A valid profile is not evidence that release checks have passed.
Discussions is enabled, with its live category IDs in `profile.toml`.
The application smoke skill does not apply to this library. Real-provider
integration tests belong to release bucket C.

Discussions use the plugin's pull graduation policy: proposals become issues when
someone will implement them, with verified bugs and explicit maintainer requests
as exceptions. Close answered threads and threads whose graduated work has landed.
Public responses use English and the sources listed in discussions.public_anchors.

Where a design choice goes depends on its state:

1. Already decided but not written down: a decision file in `decisions/`, added
   in a PR. No issue or discussion.
2. An open question nobody is going to implement yet: a discussion in Ideas.
3. Someone will implement it but the design is not settled: an issue labeled
   `needs-design`, graduated from its discussion when that moment comes.

`needs-design` measures how ready an issue is for implementation; it is not a
place to hold a conversation.

Agent instructions live in the root `AGENTS.md` only; `CLAUDE.md` contains
`@AGENTS.md`. There are no guides per module: a rule for several files goes to the
root documents, and a trap in one file is a comment in that file.

The plugin's init validator requires Python 3.11+, independently of the library's
Python >=3.10,<3.14 support. Run the installed plugin's
`skills/init/scripts/validate_profile.py --root <checkout>` using a suitable Python.

Local overlays may change only the preference fields allowed by schema v1
(owner language, command-document path, upstream checkouts, announcement
channels and smoke URLs). They cannot override gates or public-language policy.

`.gitattributes` export-ignore affects Git archives. It does not prove exclusion
from Hatch-built wheel/sdist artifacts; inspect their contents during packaging.
