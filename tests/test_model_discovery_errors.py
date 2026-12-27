"""Model listings must keep the reason the provider gave for an error."""

import httpx
import pytest

from esperanto.model_discovery import PROVIDER_MODELS_REGISTRY, _model_cache

SECRET = "key-that-must-not-leak"

# These return a fixed list and never call an API.
STATIC = {
    "anthropic", "azure", "deepgram", "jina", "minimax",
    "perplexity", "transformers", "vertex", "voyage",
}
LISTINGS = sorted(set(PROVIDER_MODELS_REGISTRY) - STATIC)


def _listing_error(monkeypatch, provider: str, response: httpx.Response) -> str:
    config = {} if provider == "ollama" else {"api_key": SECRET}
    if provider in ("ollama", "openai-compatible"):
        config["base_url"] = "http://localhost/v1"
    monkeypatch.setattr("esperanto.model_discovery.httpx.get", lambda *args, **kwargs: response)
    _model_cache.clear()
    with pytest.raises(RuntimeError) as exc:
        PROVIDER_MODELS_REGISTRY[provider](**config)
    assert SECRET not in str(exc.value)
    return str(exc.value)


@pytest.mark.parametrize("provider", LISTINGS)
@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "No access"}},
        {"error": "No access"},
        {"detail": "No access"},
        {"message": "No access", "id": "1"},
    ],
    ids=["error-object", "error-string", "detail", "message"],
)
def test_known_message_is_shown_alone(monkeypatch, provider, body):
    message = _listing_error(monkeypatch, provider, httpx.Response(403, json=body))
    assert message.endswith(" API error: No access")


@pytest.mark.parametrize("provider", LISTINGS)
@pytest.mark.parametrize(
    "content, expected",
    [
        (b'{"reason": "No access"}', 'HTTP 403: {"reason": "No access"}'),
        (b'{"error": null}', 'HTTP 403: {"error": null}'),
        (b"<h1>Forbidden</h1>", "HTTP 403: <h1>Forbidden</h1>"),
        (b"", "HTTP 403"),
    ],
    ids=["unknown-field", "null-error", "html", "empty"],
)
def test_other_body_is_shown(monkeypatch, provider, content, expected):
    message = _listing_error(monkeypatch, provider, httpx.Response(403, content=content))
    assert message.endswith(f" API error: {expected}")
