# Contributing to Esperanto

Thank you for considering contributing to Esperanto! Before you start, please read our [Architecture & Design Principles](ARCHITECTURE.md) — it explains the core decisions behind the project and will help you write contributions that align with the project's direction.

**Which document wins.** The design decisions in [`decisions/`](decisions/) are the authority. When documents disagree, the order is: an active decision file > [`ARCHITECTURE.md`](ARCHITECTURE.md) > every other document (this guide, `AGENTS.md`, `docs/`). A PR that finds a contradiction fixes the lower document in the same PR.

## Before You Start

### Read the Architecture Guide

The most common reason PRs need significant rework is a mismatch with our design principles. The [ARCHITECTURE.md](ARCHITECTURE.md) covers:

- **Provider parity**: New features must work across all (or most) providers
- **Provider tiers**: When a new provider class is justified vs. using OpenAI-Compatible
- **Testing philosophy**: What we expect in terms of test coverage

### Open an Issue First

For non-trivial changes (new features, new providers, architectural changes), **open an issue before writing code**. This lets us discuss the design and avoid wasted effort. Bug fixes and documentation improvements can go straight to a PR.

## How to Contribute

### Reporting Security Vulnerabilities

**Do not report security issues through public issues or PRs.** Please follow our
[Security Policy](SECURITY.md) to report them privately.

### Reporting Bugs

Before creating bug reports, check the issue list. When creating a bug report, include:

* A clear and descriptive title
* Steps to reproduce the problem
* Expected vs. actual behavior
* Error messages and stack traces
* Provider and model being used

### Suggesting Features

Open an issue with:

* A description of the feature
* Which providers it would apply to (ideally all of them)
* Example usage code showing the desired API

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run the default offline suite with `make test`
5. Commit your changes using [conventional commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, etc.) — pre-commit hooks run `ruff check` and `mypy` automatically on commit
6. Push and open a Pull Request

#### PR Guidelines

* **Read [ARCHITECTURE.md](ARCHITECTURE.md)** before implementing
* Follow existing code style and patterns
* Write tests for new features — test across all affected providers
* Update documentation for any user-facing changes
* Keep commits focused and atomic
* One feature/fix per PR

## Development Setup

1. Clone the repository:
```bash
git clone https://github.com/lfnovo/esperanto.git
cd esperanto
```

2. Bootstrap the environment in one step:
```bash
make setup
```
This creates the virtual environment and installs all dependencies (`uv venv && uv sync --all-extras`). Then activate it:
```bash
source .venv/bin/activate
```

<details>
<summary>Or set it up manually</summary>

```bash
uv venv
source .venv/bin/activate
uv sync --group dev
```

If you need the `transformers` extra (for local model support):
```bash
uv sync --group dev --extra transformers
```
</details>

3. Activate the pre-commit hooks:
```bash
pre-commit install
```

To run all hooks manually against the whole codebase:
```bash
pre-commit run --all-files
```

The hooks run `ruff check` and `mypy src/esperanto` — the same commands enforced in `.github/workflows/lint.yml`. They delegate to `uv run` so they use the exact versions from `pyproject.toml`.

4. Run the offline suite
```bash
uv sync --locked --all-extras
make test
```

The default offline suite excludes `tests/integration` and tests marked
`release` or `hf_model`. It permits connections to `127.0.0.1`
and Unix sockets, clears provider settings and disables Google credential
discovery. Use `monkeypatch.setenv` for test credentials. Keep credential
checks and network probes out of collection. In integration tests use
`@pytest.mark.release_skipif(lambda: not os.getenv("EXAMPLE_API_KEY"), reason="missing key")`
so the condition runs after release credentials load.

To test local models, run `uv run pytest tests/providers -m hf_model` with
all extras installed. The first run downloads Hugging Face weights. CI runs
these tests separately and caches the weights.

5. Run linting:
```bash
uv run ruff check .
```

Fix auto-fixable issues:
```bash
uv run ruff check . --fix
```

The project's ruff configuration is in `pyproject.toml` and enforces:
- Line length of 88 characters
- Standard Python style rules (E, F)
- Import sorting (I)

## CI scope

The offline job runs `make test` on Python 3.10–3.13 and adds coverage reporting
through `PYTEST_ARGS`. Reproduce the coverage gate locally with
`make test PYTEST_ARGS="--cov=esperanto --cov-report=term-missing --cov-fail-under=79"`.
Publishing waits for this matrix on the same commit.

On pull requests, [the scope check](scripts/ci_scope.py) compares the merge
base with the PR head. It examines both sides of renames and includes deleted
paths. Required jobs still report their status, but skip dependency installation,
Python tests and lint when **every** changed file is one of the following.

- Markdown at the repository root or under `docs/`, `decisions/` or `.maintainer/`
- `AGENTS.md` or `CLAUDE.md` instructions at any depth
- `.maintainer/profile.toml`

Fixtures, executable examples, dependencies, build or workflow changes,
unknown paths, mixed PRs and unavailable diffs run the full checks.
Pushes to `main`, tags and manual publication always run the offline suite.
Only PRs and pushes to `main` run the separate Hugging Face job. Neither tag
nor manual publication depends on downloading model weights.

## Release Tests

The `tests/integration/` directory contains tests that call real provider APIs. These are marked with the `release` pytest marker and are excluded from the default `uv run pytest` run to avoid accidental API charges.

To run release tests:

```bash
uv run pytest -m release
```

**Important:**
- These tests cost real money — they make live API calls to provider endpoints.
- They require provider API keys to be set in a `.env` file at the repo root.
- They are deliberately excluded from CI. Running them is a local-only ritual, intended for maintainers to verify everything works end-to-end before publishing a release.
- Do not add release tests to the default test scope, and do not run them in automated pipelines.

### Provider credentials reference

Each release-gated test class is `skipif`-gated on the env vars its provider needs. Set whichever subset you want to validate; tests without configured credentials skip cleanly. Common envs:

| Provider | Required env vars |
|----------|-------------------|
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google (Gemini) | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| Vertex AI | `VERTEX_PROJECT` or `GOOGLE_CLOUD_PROJECT` (auth auto-discovered: ADC, `GOOGLE_APPLICATION_CREDENTIALS`, or `gcloud auth application-default login`) |
| Azure OpenAI | `AZURE_OPENAI_API_KEY[_LLM/_EMBEDDING/_STT/_TTS]` + `AZURE_OPENAI_ENDPOINT[_*]` + `AZURE_OPENAI_API_VERSION[_*]`; for TTS also `AZURE_OPENAI_DEPLOYMENT_NAME_TTS` |
| Ollama | none — auto-probes `http://localhost:11434`. Override with `OLLAMA_BASE_URL` or `OLLAMA_API_BASE` for remote/non-default. |
| Mistral | `MISTRAL_API_KEY` |
| Groq | `GROQ_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| xAI | `XAI_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Perplexity | `PERPLEXITY_API_KEY` (note: tool-calling tests skip — Perplexity API doesn't support tools) |
| MiniMax | `MINIMAX_API_KEY` |
| SiliconFlow | `SILICONFLOW_API_KEY` |
| Z.ai | `ZAI_API_KEY` |
| Eden AI | `EDENAI_API_KEY`; optional `EDENAI_BASE_URL` to target the EU endpoint |
| DashScope (Qwen) | `DASHSCOPE_API_KEY` |
| Jina | `JINA_API_KEY` |
| Voyage | `VOYAGE_API_KEY` |
| ElevenLabs | `ELEVENLABS_API_KEY` |
| Deepgram | `DEEPGRAM_API_KEY` |
| Transformers (local reranker) | none — gates on `sentence-transformers` package being installed |
| OpenAI-compatible (LiteLLM, vLLM, Together, etc.) | `OPENAI_COMPATIBLE_BASE_URL[_LLM/_EMBEDDING/_STT/_TTS]` (required); `OPENAI_COMPATIBLE_API_KEY[_*]` (optional — local servers like LiteLLM may not need auth; cloud-hosted ones like Together do) |

If a test fails with a "deployment not found" or similar provider-specific error rather than skipping, it usually means partial credentials are set (e.g., API key but no endpoint for Azure). The skipif gates require all the env vars the provider's `__post_init__` actually reads.

### Release-test playbook

A start-to-finish runbook for the release-time validation ritual.

**1. Pre-flight**

```bash
# Be on main, fully synced
git checkout main
git pull --ff-only

# Working tree clean (release tests must not be polluted by WIP changes)
git status

# .env loaded with the credentials you want to exercise
ls .env
```

The release suite is meant to be run from `main` against the code about to ship — do not run it from a feature branch unless you're specifically validating that branch.

**2. Run the full suite**

```bash
uv run pytest -m release
```

Expected runtime: **~2-3 minutes** with credentials for ~15 providers configured. Rough cost: **<$0.50 per full run** (most provider calls are short prompts to small models). Costs scale with how many providers your `.env` enables.

For a quick smoke before the full run:

```bash
# Just chat completion across providers (fastest, cheapest)
uv run pytest -m release tests/integration/test_chat_completion_real.py

# Just one provider, all surfaces
uv run pytest -m release -k TestOpenAI

# Just the streaming path (highest regression-prevention value)
uv run pytest -m release -k "streaming"
```

**3. Interpret results**

Each test reports as one of:

| Result | Meaning | Action |
|--------|---------|--------|
| `PASSED` | Real API call succeeded | None |
| `SKIPPED` | Required env var(s) not set, or known-unsupported feature (e.g. Perplexity tool calling) | None — gating works as designed |
| `XFAIL` | Known-broken test, tracked in a follow-up issue (e.g. `xfail(reason="see #N")`) | None — fix lands when the linked issue is resolved |
| `XPASS` | Known-broken test that unexpectedly passed | Investigate — flip the `xfail` to expected-pass and close the linked issue |
| `FAILED` | Real regression, env mismatch, or provider API change | Triage (next section) |

Healthy release run looks like: many PASS, some SKIPPED (providers without credentials), 0 FAILED.

**4. Triage failures**

When something fails, distinguish:

- **Provider parity bug** (Esperanto's fault): the test caught an inconsistency between what users get from one provider vs another. Fix in the provider source under `src/esperanto/providers/`. Example: Azure streaming yielding empty-`choices` chunks (PR #179).
- **Provider API change** (their fault): the underlying provider deprecated a model, changed an endpoint, or evolved a request format. Fix in the provider source or in test defaults. Example: Google `text-embedding-004` deprecated on v1beta (#177).
- **Test infrastructure bug**: the test gating, fixture, or assertion is wrong. Fix in `tests/integration/test_*_real.py`.
- **Env mismatch**: partial credentials, wrong deployment name, expired token. Fix your `.env` or skip cleanly via skipif tightening.

For non-trivial failures, file a follow-up issue rather than blocking the release. Mark the failing tests `@pytest.mark.xfail(reason="see #N")` so the suite stays green for the next maintainer.

**5. Where in the release process to run this**

Run the release suite **before tagging a release** — it's the last gate that catches cross-provider regressions the mocked unit tests can't. Specifically:

1. Cut a release branch (or work on `main` if shipping straight from there).
2. Update `CHANGELOG.md` with the release version and date.
3. Run `uv run pytest` (default, mocked) — must be green.
4. Run `uv run ruff check .` and `uv run mypy src/esperanto` — must be green.
5. **Run `uv run pytest -m release`** — must be green or have only known-tracked xfails.
6. Bump the version, regenerate `uv.lock`, update the supported line in
   `SECURITY.md` when the minor version changes, and run `make package-check`
   against the exact candidate — its clean-room wheel/sdist checks must be green.
7. Commit the release cut, then repeat any gate invalidated by that commit.
8. After the explicit release GO, run `make tag`; its tag push triggers the
   publish workflow.

If a gate surfaces a real regression, the release waits.

**6. Audio fixture**

`tests/fixtures/sample.mp3` is a committed 8-second MP3 used by the STT release tests. The test asserts the transcription contains `"Supernova"` (case-insensitive substring). The rest of `tests/fixtures/` is gitignored — only `sample.mp3` is committed via a `.gitignore` negation pattern.

If you replace the fixture with a different clip, update `EXPECTED_TRANSCRIPT_FRAGMENT` in `tests/integration/test_stt_real.py`.

**7. Local Ollama coverage (optional)**

The Ollama tests auto-probe `http://localhost:11434/api/tags`. To enable local Ollama coverage:

```bash
# Install Ollama (one-time): https://ollama.com/
ollama serve  # if not already running

# For tool-calling tests specifically, pull qwen3:32b
ollama pull qwen3:32b

# Tests will now auto-detect and run
uv run pytest -m release -k "Ollama"
```

For remote Ollama, set `OLLAMA_BASE_URL=https://your-ollama-host`.

## Adding a New Provider

This is the most common type of contribution. To keep Esperanto maintainable, we have clear criteria for what we accept.

### Acceptance Criteria

| Scenario | What to do |
|----------|------------|
| **OpenAI-compatible, no extra dependency** (just a different base_url and API key) | Add a profile in `src/esperanto/providers/llm/profiles.py`. We accept these for providers that meet the [notability bar](decisions/D-009-provider-notability-bar.md) (supported by other major libraries, public evidence of adoption, public docs, and a commitment to maintain the code). Profiles are ~6 lines of config, so the maintenance cost is minimal. |
| **OpenAI-compatible but needs custom behavior** (custom headers, special error handling, unique parameters) | Open an issue first. May justify a class extending `OpenAICompatibleLanguageModel`, but we'll evaluate case by case. |
| **Fundamentally different API** (non-OpenAI message format, unique auth) | Open an issue first. Needs a first-class provider class that meets the same [notability bar](decisions/D-009-provider-notability-bar.md) and talks to the API with Esperanto's own clients: provider SDKs are not accepted, not even as extras ([D-025](decisions/D-025-base-install-reaches-provider-apis.md)). |
| **Doesn't meet the above criteria** | Register it yourself at runtime using `AIFactory.register_openai_compatible_profile()` in your own code. No PR needed — this is a feature, not a limitation. |

### Checklist

This is the one add-a-provider checklist. Other guides (`AGENTS.md`, `ARCHITECTURE.md`, the provider-type guides under `src/esperanto/providers/`) describe the patterns for each model type and link here instead of repeating the steps.

Most new providers are OpenAI-compatible endpoints and need only a **profile**. A **class** is for an API that a profile cannot express: open an issue first describing the provider and why a profile is not enough, then read the base class for the model type and 2-3 sibling providers.

**Register it**

- [ ] Profile: add an `OpenAICompatibleProfile` to `BUILTIN_PROFILES` in `src/esperanto/providers/llm/profiles.py`, with `capabilities` listing every modality it serves and `default_models={"language": ...}` (not the deprecated `default_model=`)
- [ ] Class: create `src/esperanto/providers/{type}/{provider}.py`, implement every abstract method of the base class, and follow the `__post_init__()` pattern (`super().__post_init__()` first, `_create_http_clients()` last); register it in `factory.py` under `_provider_modules["{type}"]`
- [ ] Class: export it from `src/esperanto/__init__.py` with a try/except import and add it to `__all__`
- [ ] Model discovery: add a discovery function to `PROVIDER_MODELS_REGISTRY` in `src/esperanto/model_discovery.py` so `AIFactory.get_provider_models()` works

**Test it**

- [ ] Tests for both sync and async paths: `tests/providers/llm/test_profiles.py` for a profile, `tests/providers/{type}/test_{provider}.py` for a class
- [ ] Run the default offline suite with `make test`, plus `uv run ruff check .` and `uv run mypy src/esperanto`

**Document it**

- [ ] Add `docs/providers/{provider}.md` and link it from `docs/README.md`
- [ ] Add the provider to both provider matrices: `README.md` and `docs/providers/README.md`
- [ ] Add its API key and base URL variables to `.env.example` and a section to `docs/configuration.md`
- [ ] Add a `CHANGELOG.md` entry under `Unreleased`

## Adding a New Feature

Features that touch the public interface (new parameters, new response fields, new methods) **must work across all relevant providers**. This is our most important design principle.

Before implementing:

1. **Open an issue** with your proposed API design
2. **Show how it works across at least 3 providers** (e.g., OpenAI, Anthropic, Google)
3. **Discuss edge cases** — what happens with providers that don't support this feature?

## Questions?

Feel free to open an issue with your question. We'll do our best to help!
