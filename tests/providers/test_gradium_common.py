"""Behavior shared by the Gradium speech-to-text and text-to-speech providers:
endpoint selection and how HTTP failures surface."""

import asyncio
import logging
from types import SimpleNamespace

import httpx
import pytest

from esperanto.providers.gradium_common import arequest, request
from esperanto.providers.stt.gradium import GradiumSpeechToTextModel
from esperanto.providers.tts.gradium import GradiumTextToSpeechModel

PROVIDERS = pytest.mark.parametrize(
    "provider", [GradiumSpeechToTextModel, GradiumTextToSpeechModel]
)


def call(gradium_http, sync: bool, method="GET"):
    """One request through the shared helper, sync or async."""
    clients = gradium_http.install(SimpleNamespace())
    if sync:
        return request(clients.client, method, "https://gradium.test/api/x")
    return asyncio.run(arequest(clients.async_client, method, "https://gradium.test/api/x"))


both = pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])


# -- endpoint ------------------------------------------------------------------


@PROVIDERS
@pytest.mark.parametrize(
    "env, expected",
    [
        (None, "https://api.gradium.ai/api"),
        ("eu.api.gradium.ai", "https://eu.api.gradium.ai/api"),
    ],
)
def test_endpoint_is_a_bare_host(gradium_env, monkeypatch, provider, env, expected):
    """Users pick a region by host name alone; scheme and path are ours."""
    if env:
        monkeypatch.setenv("GRADIUM_API", env)
    assert provider().base_url == expected


@PROVIDERS
@pytest.mark.parametrize(
    "env", ["https://eu.api.gradium.ai", "eu.api.gradium.ai/api", "eu.api.gradium.ai ", "host?x", "host#x", "user@host", "host\\evil"]
)
def test_malformed_endpoint_is_rejected(gradium_env, monkeypatch, provider, env):
    """A URL where a host is expected would build a broken URL silently."""
    monkeypatch.setenv("GRADIUM_API", env)
    with pytest.raises(ValueError, match="Invalid Gradium endpoint"):
        provider()


@PROVIDERS
def test_base_url_overrides_the_endpoint(gradium_env, monkeypatch, provider):
    """base_url stays a full URL, as for every Esperanto provider (proxies,
    self-hosted gateways)."""
    monkeypatch.setenv("GRADIUM_API", "eu.api.gradium.ai")
    assert provider(base_url="http://localhost:8080/api/").base_url == (
        "http://localhost:8080/api"
    )


@PROVIDERS
def test_missing_api_key_is_a_clear_error(gradium_env, monkeypatch, provider):
    """Fail at construction, naming the variable, not at the first request."""
    monkeypatch.delenv("GRADIUM_API_KEY")
    with pytest.raises(ValueError, match="GRADIUM_API_KEY"):
        provider()


# -- HTTP failures -------------------------------------------------------------


@both
def test_server_errors_are_retried(gradium_http, sync):
    """Transient 5xx (overloaded worker, gateway) must not fail the call."""
    gradium_http.reply(
        httpx.Response(503, text="unavailable"),
        httpx.Response(500, text="error from server 1011: internal"),
        httpx.Response(200, text="ok"),
    )
    assert call(gradium_http, sync).text == "ok"
    assert len(gradium_http.requests) == 3


@both
def test_retries_are_bounded(gradium_http, sync):
    """A persistent outage surfaces as an error after a few attempts."""
    gradium_http.reply(httpx.Response(503, text="unavailable"))
    with pytest.raises(RuntimeError, match=r"unavailable \(HTTP 503\)"):
        call(gradium_http, sync)
    assert len(gradium_http.requests) == 3


@both
def test_redirect_is_logged_and_fails(gradium_http, caplog, sync):
    """A redirect would carry the API key to another host: it is not
    followed, and the log says where it pointed."""
    gradium_http.reply(
        httpx.Response(302, headers={"location": "https://elsewhere.test/"})
    )
    with caplog.at_level(logging.WARNING, logger="esperanto.providers.gradium_common"):
        with pytest.raises(RuntimeError, match="HTTP 302"):
            call(gradium_http, sync=sync)
    assert "https://elsewhere.test/" in caplog.text


@both
def test_error_names_the_message_and_session(gradium_http, sync):
    """Errors carry Gradium's own message (JSON for auth failures) and the
    session id support needs."""
    gradium_http.reply(
        httpx.Response(
            401,
            json={"detail": "Invalid or expired API key"},
            headers={"x-gradium-session-id": "sess-1"},
        )
    )
    with pytest.raises(RuntimeError) as exc_info:
        call(gradium_http, sync=sync)
    assert str(exc_info.value) == (
        "Gradium API error: Invalid or expired API key (HTTP 401)"
        " (request_id: sess-1)"
    )


@both
def test_post_errors_are_not_retried(gradium_http, sync):
    gradium_http.reply(httpx.Response(503, text="unavailable"))
    with pytest.raises(RuntimeError, match="HTTP 503"):
        call(gradium_http, sync, method="POST")
    assert len(gradium_http.requests) == 1
