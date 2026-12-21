"""Regression tests for Vertex authentication through the real provider APIs."""

import builtins
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from esperanto.providers.llm.vertex import VertexLanguageModel
from esperanto.providers.vertex_auth import VertexAuthMixin


class _Credentials:
    def __init__(self, on_refresh=lambda: None):
        self.valid = False
        self.token = None
        self.refresh_calls = 0
        self.on_refresh = on_refresh

    def refresh(self, request):
        self.refresh_calls += 1
        self.on_refresh()
        self.token = "refreshed-token"
        self.valid = True


class _Dummy(VertexAuthMixin):
    pass


def test_twenty_simultaneous_sync_callers_share_one_refresh():
    started = threading.Event()
    release = threading.Event()
    barrier = threading.Barrier(20)
    credentials = _Credentials(lambda: (started.set(), release.wait(3)))
    model = _Dummy()
    model._credentials = credentials

    def get_token():
        barrier.wait(timeout=3)
        return model._get_access_token()

    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = [pool.submit(get_token) for _ in range(20)]
        try:
            assert started.wait(3)
            time.sleep(0.1)
        finally:
            release.set()
        assert [future.result(timeout=3) for future in futures] == [
            "refreshed-token"
        ] * 20
    assert credentials.refresh_calls == 1


@pytest.mark.parametrize("error_type", [ValueError, ImportError, ModuleNotFoundError])
def test_explicit_adc_error_does_not_switch_identity(monkeypatch, error_type):
    monkeypatch.setenv("VERTEX_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/missing/adc.json")
    error = error_type("bad ADC configuration")
    with (
        patch("google.auth.default", side_effect=error),
        patch("esperanto.providers.vertex_auth.subprocess.run") as run,
    ):
        with pytest.raises(RuntimeError, match="bad ADC configuration") as failure:
            VertexLanguageModel(model_name="gemini-2.0-flash")
    assert failure.value.__cause__ is error
    run.assert_not_called()


@pytest.mark.parametrize("error_type", [ValueError, ImportError, ModuleNotFoundError])
def test_adc_warning_and_gcloud_success(monkeypatch, caplog, error_type):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    model = _Dummy()
    with (
        caplog.at_level(logging.WARNING),
        patch("google.auth.default", side_effect=error_type("bad ADC configuration")),
        patch(
            "esperanto.providers.vertex_auth.subprocess.run",
            return_value=SimpleNamespace(stdout="cli-token\n"),
        ) as run,
    ):
        model._load_credentials()
        assert model._get_access_token() == "cli-token"
        assert model._get_access_token() == "cli-token"
    assert "bad ADC configuration" in caplog.text
    run.assert_called_once()


@pytest.mark.parametrize("error_type", [ValueError, ImportError, ModuleNotFoundError])
def test_adc_and_gcloud_failure_then_recovery(monkeypatch, error_type):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    model = _Dummy()
    adc_error = error_type("bad ADC configuration")
    cli_error = FileNotFoundError("gcloud unavailable")
    with (
        patch("google.auth.default", side_effect=adc_error),
        patch(
            "esperanto.providers.vertex_auth.subprocess.run",
            side_effect=[cli_error, SimpleNamespace(stdout="recovered-token\n")],
        ) as run,
    ):
        model._load_credentials()
        with pytest.raises(RuntimeError) as failure:
            model._get_access_token()
        assert "bad ADC configuration" in str(failure.value)
        assert "gcloud unavailable" in str(failure.value)
        assert failure.value.__cause__ is adc_error
        assert failure.value.__context__ is cli_error
        assert model._get_access_token() == "recovered-token"
    assert run.call_count == 2


@pytest.mark.parametrize("explicit_env", [False, True])
def test_missing_google_auth_keeps_gcloud_fallback(monkeypatch, explicit_env):
    if explicit_env:
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/explicit/adc.json")
    else:
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    original_import = builtins.__import__

    def import_without_google_auth(name, *args, **kwargs):
        if name == "google.auth":
            raise ModuleNotFoundError("google-auth unavailable", name="google.auth")
        return original_import(name, *args, **kwargs)

    model = _Dummy()
    with patch("builtins.__import__", side_effect=import_without_google_auth):
        model._load_credentials()
    with patch(
        "esperanto.providers.vertex_auth.subprocess.run",
        return_value=SimpleNamespace(stdout="cli-token\n"),
    ) as run:
        assert model._get_access_token() == "cli-token"
    run.assert_called_once()


@pytest.mark.parametrize("explicit_env", [False, True])
def test_missing_google_auth_dependency_is_an_adc_error(
    monkeypatch, caplog, explicit_env
):
    if explicit_env:
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/explicit/adc.json")
    else:
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    original_import = builtins.__import__
    error = ModuleNotFoundError("dependency unavailable", name="google_dependency")

    def import_with_missing_dependency(name, *args, **kwargs):
        if name == "google.auth":
            raise error
        return original_import(name, *args, **kwargs)

    model = _Dummy()
    with (
        patch("builtins.__import__", side_effect=import_with_missing_dependency),
        patch(
            "esperanto.providers.vertex_auth.subprocess.run",
            return_value=SimpleNamespace(stdout="cli-token\n"),
        ) as run,
        caplog.at_level(logging.WARNING),
    ):
        if explicit_env:
            with pytest.raises(RuntimeError, match="dependency unavailable") as failure:
                model._load_credentials()
            assert failure.value.__cause__ is error
            run.assert_not_called()
        else:
            model._load_credentials()
            assert model._get_access_token() == "cli-token"
            assert "dependency unavailable" in caplog.text
            run.assert_called_once()
