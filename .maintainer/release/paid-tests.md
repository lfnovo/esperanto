# Paid API tests

The `tests/integration/` directory contains tests that call real provider APIs. These are marked with the `release` pytest marker and are excluded from the default `uv run pytest` run to avoid accidental API charges.

To run release tests:

```bash
uv run pytest -m release
```

**Important:**
- Tests that call a hosted provider cost real money. Only the local ones (Ollama, Transformers) are free.
- Set the credentials of the providers you want to exercise in a `.env` file at the repo root.
- They are deliberately excluded from CI. Running them is a local-only ritual, intended for maintainers to verify everything works end-to-end before publishing a release.
- Do not add release tests to the default test scope, and do not run them in automated pipelines.

In these tests, gate on credentials with a function, so the condition runs after
the release credentials load:
`@pytest.mark.release_skipif(lambda: not os.getenv("EXAMPLE_API_KEY"), reason="missing key")`.

## Provider credentials reference

Each release-gated test class is `skipif`-gated on the env vars its provider needs. Set whichever subset you want to validate; tests without configured credentials skip cleanly. Common envs:

| Provider | Required env vars |
|----------|-------------------|
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google (Gemini) | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| Vertex AI | `VERTEX_PROJECT` or `GOOGLE_CLOUD_PROJECT` (auth auto-discovered: ADC, `GOOGLE_APPLICATION_CREDENTIALS`, or `gcloud auth application-default login`). For Cloud TTS with user ADC, set `GOOGLE_CLOUD_QUOTA_PROJECT` to an authorized quota project |
| Azure OpenAI | `AZURE_OPENAI_API_KEY[_LLM/_EMBEDDING/_STT/_TTS]` + `AZURE_OPENAI_ENDPOINT[_*]` + `AZURE_OPENAI_API_VERSION[_*]`; for TTS also `AZURE_OPENAI_DEPLOYMENT_NAME_TTS` |
| Ollama | none — auto-probes `http://localhost:11434`. Override with `OLLAMA_BASE_URL` or `OLLAMA_API_BASE` for remote/non-default. |
| Mistral | `MISTRAL_API_KEY`. TTS uses the Paul - Sad preset. Set `MISTRAL_TTS_VOICE_ID` to test another voice supported by the selected model. |
| Groq | `GROQ_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| xAI | `XAI_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Perplexity | `PERPLEXITY_API_KEY` (note: tool-calling tests skip — Sonar on `/chat/completions` rejects custom tools, see #547) |
| MiniMax | `MINIMAX_API_KEY` |
| SiliconFlow | `SILICONFLOW_API_KEY` |
| Z.ai | `ZAI_API_KEY` |
| Eden AI | `EDENAI_API_KEY`; optional `EDENAI_BASE_URL` to target the EU endpoint |
| DashScope (Qwen) | `DASHSCOPE_API_KEY` |
| Jina | `JINA_API_KEY` |
| Voyage | `VOYAGE_API_KEY` |
| ElevenLabs | `ELEVENLABS_API_KEY` |
| Deepgram | `DEEPGRAM_API_KEY` |
| Cohere | `COHERE_API_KEY` |
| Transformers (local reranker) | none — gates on `sentence-transformers` package being installed |
| OpenAI-compatible (LiteLLM, vLLM, Together, etc.) | `OPENAI_COMPATIBLE_BASE_URL[_LLM/_EMBEDDING/_STT/_TTS]` (required); `OPENAI_COMPATIBLE_API_KEY[_*]` (required by the embedding tests; optional in the others — local servers like LiteLLM may not need auth, cloud-hosted ones like Together do) |

If a test fails with a "deployment not found" or similar provider-specific error rather than skipping, it usually means partial credentials are set (e.g., API key but no endpoint for Azure). The skipif gates require all the env vars the provider's `__post_init__` actually reads.

## Release-test playbook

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
| `SKIPPED` | Required env var(s) not set, or known-unsupported feature (e.g. tool calling with Perplexity Sonar) | None — gating works as designed |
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

A regression introduced by the candidate blocks the release. For a failure you confirmed already existed before it, open an issue and mark the test `@pytest.mark.xfail(reason="see #N")`.

**5. Where in the release process to run this**

Before the tag, as bucket C of the [runbook](runbook.md). A real regression holds the release.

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

Chat and tools use `OLLAMA_TEST_MODEL` (default `qwen3:32b`). Choose a model with tool support. Embeddings require `nomic-embed-text`. The tests check installed tags before calling the model.

For remote Ollama, set `OLLAMA_BASE_URL=https://your-ollama-host`.
