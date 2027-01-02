# Contributing to Esperanto

How work enters the repository and what a PR needs to leave it. Coding rules, for people and agents alike: [AGENTS.md](AGENTS.md). Map of the code: [ARCHITECTURE.md](ARCHITECTURE.md). When documents disagree, an active [decision](decisions/README.md) wins, then ARCHITECTURE.md.

Security problems go through [SECURITY.md](SECURITY.md), never a public issue.

## Before you start
<!-- shared: same text in every lfnovo repository -->

| You have | Do |
|---|---|
| A small bug fix or a docs fix | Open a PR directly |
| A feature, a public interface change or a new provider | Propose it in a discussion. Once someone will implement it, it becomes an issue; wait for its `ready` label |
| A question | Open a discussion |

Search open issues **and open PRs** for the same work first. To take an issue, ask for it in a comment and wait to be assigned.

An issue is **ready** when it has:

- a problem anyone can reproduce, or a use case with example code;
- a settled design. If a question appears later, ask in the issue;
- acceptance criteria that can be checked one by one;
- the search that finds every affected place, not only a list of files;
- links to the external API's docs, when it depends on one.
<!-- /shared -->

For a feature, the issue also shows the call on at least three providers and says what happens on those that cannot support it ([D-001](decisions/D-001-provider-parity.md)).

## Setup

```bash
git clone https://github.com/lfnovo/esperanto.git && cd esperanto
make setup                     # virtual environment and all extras
uv run pre-commit install      # ruff and mypy on each commit
make test                      # offline, no credentials
```

## Before you open the PR
<!-- shared: same text in every lfnovo repository -->

- [ ] One subject per PR, with a [conventional](https://www.conventionalcommits.org/) title (`fix:`, `feat:`, `docs:`)
- [ ] Every acceptance criterion of the issue is done, or the PR says which is not and why
- [ ] The checks and "done" lists in AGENTS.md pass, and the diff holds up against `REVIEW.md`
- [ ] `CHANGELOG.md` has an entry under `Unreleased` if a user can notice the change
- [ ] The description lists the decisions the PR follows, contradicts or adds, or says "none"

**Changelog entry.** One or two sentences on what changes for the user and what they must do, with the issue number, in the existing section for its type. Mark it **Breaking** only when working code has to change.

**CI on a first PR** waits for a maintainer to approve it. If it does not start, comment on the PR.

**Review.** Answer each finding with the commit that fixes it or the reason it does not apply. Bots can be wrong; check before you change code.
<!-- /shared -->

A documentation-only PR skips the Python jobs; [`scripts/ci_scope.py`](scripts/ci_scope.py) says which files count. To reproduce the coverage gate: `make test PYTEST_ARGS="--cov=esperanto --cov-fail-under=79"`. Tests that download Hugging Face weights run apart: `uv run pytest tests/providers -m hf_model`.

## Changelog

The changelog entry is a new file in [`changelog.d/`](changelog.d/README.md), not an edit to `CHANGELOG.md`: `changelog.d/+<branch>.<type>.md`, where `<type>` is `added`, `changed`, `deprecated`, `removed`, `fixed` or `security`. It holds the entry's text, with the issue number at the end. Only the release PR changes `CHANGELOG.md`, with `make changelog`. `make changelog-draft` previews the next section.

The **Changelog** check fails a PR with no fragment or one that edits `CHANGELOG.md`. A maintainer applies `skip-changelog` when users will not notice the change, or to correct an old entry.

## New provider

You may not need a PR: `AIFactory.register_openai_compatible_profile()` adds any OpenAI-compatible endpoint in your own code ([how](docs/providers/openai-compatible.md)).

To be included, a provider must already be supported by other major libraries, show public adoption and have public docs, and you must commit to maintaining it ([D-009](decisions/D-009-provider-notability-bar.md)). Answer the four points in the issue. Then pick the form in [ARCHITECTURE.md](ARCHITECTURE.md#three-ways-to-add-a-provider).

- [ ] Profile: add it to `BUILTIN_PROFILES` with its `capabilities` and `default_models`
- [ ] Class: implement every abstract method, sync and async; register it in `_provider_modules`; export it from `src/esperanto/__init__.py`
- [ ] Model listing: add it to `PROVIDER_MODELS_REGISTRY`
- [ ] Tests: `test_profiles.py` for a profile, `tests/providers/{type}/test_{provider}.py` for a class, plus the cross-provider suites
- [ ] Docs: `docs/providers/{provider}.md` with a link in `docs/README.md`, the tables in `README.md` and `docs/providers/README.md`, `docs/configuration.md` and `.env.example`

Leave out any capability that has no shared interface yet, and say so in the PR.

## Maintainers

Release and paid API tests: [`.maintainer/release/`](.maintainer/release/runbook.md). Labels and triage: [`.maintainer/triage.md`](.maintainer/triage.md).
