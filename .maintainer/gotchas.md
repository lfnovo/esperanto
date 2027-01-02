# Gotchas

- Provider parity is a release concern. Changes to base classes, common types,
  factory registration or utilities require checks across affected providers.
  Read ARCHITECTURE.md before evaluating behavior.
- Base initialization must precede provider configuration; create HTTP clients
  after keys, URLs and inherited configuration have been resolved.
- Bare installs must remain usable without the transformers or validation extras.
  Editable checkout imports do not prove that a built package works.
- make test delegates to the default pytest suite. pyproject.toml excludes the
  release marker, but new tests must still mock external calls. Never run the
  release marker as ordinary validation.
- CI runs the offline suite on every supported Python version, with all extras,
  except on documentation-only pull requests, where it skips the suite.
  Record which environments actually ran; do not claim the full supported range
  from one local run.
- make ruff uses --fix; the release check is the non-mutating command from
  AGENTS.md. make lint checks a broader scope than CI's mypy src/esperanto.
- make tag creates AND pushes a version tag. publish.yml publishes on v* tag
  pushes and manual dispatch. Neither path is a pre-publication validation step.
- create-tag.yml is a separate tag-writing path. Its success message is not proof
  that Publish ran; verify the downstream workflow and index artifacts explicitly.
- Publish runs the offline suite, then rebuilds the package. Local artifact hashes
  cannot be claimed as the identities of those uploaded by CI.
- pyproject.toml and the Esperanto entry in uv.lock declare the same version.
  Regenerate the lock after a version change and commit them together.
- Integration skips mean missing coverage, not passed provider checks. Separate
  environment failures, stale assertions and real regressions. Existing guidance
  allows tracked xfails; do not hide a new regression under an unreviewed xfail.
- STT real-API tests use the committed tests/fixtures/sample.mp3. Audio tests can
  leave local outputs; inspect status and remove only files created by the run.
- Changelog entries are fragments in changelog.d/; only the release PR writes
  CHANGELOG.md, with make changelog. Do not bring back merge=union: GitHub merges
  in bare repositories, which ignore .gitattributes, and where union does apply
  it stacks sections without a blank line. The Changelog check guards CHANGELOG.md
  edits itself because towncrier check skips itself when the news file changes.
