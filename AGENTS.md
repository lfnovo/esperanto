# Esperanto

One interface to many AI providers (LLM, embedding, reranking, speech-to-text, text-to-speech). Users change provider by changing one argument, so **the same call must behave the same way everywhere**.

- What your change reaches: @ARCHITECTURE.md
- How to start and how to open a PR: @CONTRIBUTING.md
- Why it is this way: @decisions/INDEX.md. Open the files that touch your change; `features.json` maps features to them. An active decision wins over any other document. If your change contradicts one, stop and ask.
- What blocks a merge: `REVIEW.md`.

## Commands

```bash
uv sync --locked --all-extras && make test   # the gate: offline, no credentials
uv run ruff check . && uv run mypy src/esperanto
make package-check                           # after touching dependencies, extras or packaging
make changelog-draft                         # the changelog entry is a file in changelog.d/, never an edit to CHANGELOG.md
```

Never run `pytest -m release` or `tests/integration/`: they call paid APIs. Tests reach only localhost; set credentials with `monkeypatch`.

## A change is done when
<!-- shared: same text in every lfnovo repository -->

- Every place with the same pattern is fixed. Search the code; a list in the issue may be incomplete.
- Its tests fail without it, and cover `None`, empty, `0`, `False`, malformed data and the limits.
- No input or data is dropped silently.
- Claims about an external API, yours or a reviewer's, link to its official docs.
- `docs/` and `CHANGELOG.md` match what the user will notice.
- You read the whole diff again after the last fix.

An old bug found on the way: fix it here if it is small and of the same kind, otherwise open an issue.
<!-- /shared -->

## A provider change is also done when

- Sync and async agree, with streaming and `to_langchain()` where the model type has them, and so do the sibling providers. Inheritance does not reach all of them: see "What your change reaches" in ARCHITECTURE.md.
- Shared behaviour is in the base class or a mixin; the provider declares only its limits and quirks ([D-024](decisions/D-024-shared-behaviour-in-base-class.md)).
- An OpenAI-compatible provider is a profile, unless it needs behaviour a profile cannot express ([D-007](decisions/D-007-provider-tiers.md)), and no provider SDK is added ([D-025](decisions/D-025-base-install-reaches-provider-apis.md)).
- Transport, options and model differences follow [ARCHITECTURE.md](ARCHITECTURE.md), and a test checks the request that is sent, natively and, where it exists, through LangChain.
- Bad input raises `ValueError` before the request; an API failure raises `RuntimeError`. No key appears in a message or log.
- A public name, signature or default argument value is deprecated before it changes ([D-023](decisions/D-023-deprecate-before-removing.md)).

`__post_init__` calls `super().__post_init__()` first and `_create_http_clients()` last. A trap that belongs to one file is a comment in that file.

Release, triage and discussions follow `.maintainer/`.
