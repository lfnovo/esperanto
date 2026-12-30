"""Regression tests for Vertex authentication through the real provider APIs."""

import asyncio
import base64
import builtins
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

import esperanto.providers.vertex_auth as vertex_auth
from esperanto.providers.embedding.vertex import VertexEmbeddingModel
from esperanto.providers.llm.vertex import VertexLanguageModel
from esperanto.providers.tts.vertex import VertexTextToSpeechModel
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


@asynccontextmanager
async def _provider(monkeypatch, modality, credentials):
    monkeypatch.setenv("VERTEX_PROJECT", "test-project")
    models = {
        "llm": lambda: VertexLanguageModel(model_name="gemini-2.0-flash"),
        "embedding": lambda: VertexEmbeddingModel(
            model_name="textembedding-gecko", config={"embed_batch_size": 2}
        ),
        "tts": lambda: VertexTextToSpeechModel(model_name="standard"),
    }
    with patch("google.auth.default", return_value=(credentials, "test-project")):
        model = models[modality]()
    requests = []

    def respond(request):
        requests.append(request)
        if modality == "llm":
            body = {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "ok"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ]
            }
        elif modality == "embedding":
            inputs = json.loads(request.content)["instances"]
            body = {"predictions": [{"embeddings": {"values": [0.1]}} for _ in inputs]}
        else:
            body = {"audioContent": base64.b64encode(b"audio").decode()}
        if request.url.path.endswith(":streamGenerateContent"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(body)}\r\n\r\n",
            )
        return httpx.Response(200, json=body)

    model.client.close()
    model.client = httpx.Client(transport=httpx.MockTransport(respond))
    await model.async_client.aclose()
    model.async_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        yield model, requests
    finally:
        await model.async_client.aclose()
        model.client.close()


async def _invoke(model, modality, *, stream=False):
    if modality == "llm":
        result = await model.achat_complete(
            [{"role": "user", "content": "hello"}], stream=stream
        )
        if stream:
            return [chunk async for chunk in result]
        return result.choices[0].message.content
    if modality == "embedding":
        return await model.aembed(["hello"])
    return (await model.agenerate_speech("hello", "en-US-Standard-A")).audio_data


@pytest.mark.parametrize("modality", ["llm", "embedding", "tts"])
@pytest.mark.parametrize("auth_method", ["credentials", "gcloud"])
async def test_provider_refresh_keeps_event_loop_responsive(
    monkeypatch, modality, auth_method
):
    started = threading.Event()
    release = threading.Event()
    timer = threading.Timer(2.0, release.set)

    def blocking_refresh():
        started.set()
        assert release.wait(3.0)

    credentials = (
        _Credentials(blocking_refresh) if auth_method == "credentials" else None
    )
    cli_calls = []

    def run_gcloud(*args, **kwargs):
        cli_calls.append(args)
        blocking_refresh()
        return SimpleNamespace(stdout="refreshed-token\n")

    monkeypatch.setattr("esperanto.providers.vertex_auth.subprocess.run", run_gcloud)
    async with _provider(monkeypatch, modality, credentials) as (model, requests):
        gaps = []
        loop = asyncio.get_running_loop()

        async def ticker():
            previous = loop.time()
            while not release.is_set():
                refresh_in_progress = started.is_set()
                await asyncio.sleep(0.01)
                now = loop.time()
                if refresh_in_progress:
                    gaps.append(now - previous)
                previous = now

        ticker_task = asyncio.create_task(ticker())
        await asyncio.sleep(0)
        timer.start()
        task = asyncio.create_task(_invoke(model, modality))
        try:
            while not started.is_set() and not release.is_set():
                await asyncio.sleep(0.005)
            wait_started = loop.time()
            while not release.is_set() and (
                loop.time() - wait_started < 0.35 or len(gaps) < 10
            ):
                await asyncio.sleep(0.005)
            blocked_during_ticks = (
                started.is_set() and not release.is_set() and not task.done()
            )
        finally:
            release.set()
            timer.cancel()
        result = await asyncio.wait_for(task, 5)
        await ticker_task

    assert blocked_during_ticks
    assert len(gaps) >= 10, gaps
    assert max(gaps) < 0.5, gaps
    assert len(requests) == 1
    assert requests[0].headers["authorization"] == "Bearer refreshed-token"
    assert result == {"llm": "ok", "embedding": [[0.1]], "tts": b"audio"}[modality]
    if credentials is not None:
        assert credentials.refresh_calls == 1
        assert not cli_calls
    else:
        assert len(cli_calls) == 1


@pytest.mark.parametrize("auth_method", ["credentials", "gcloud"])
async def test_twenty_async_calls_overlap_and_share_one_refresh(
    monkeypatch, auth_method
):
    started = threading.Event()
    release = threading.Event()
    timer = threading.Timer(2.0, release.set)

    def block():
        started.set()
        assert release.wait(3.0)

    credentials = _Credentials(block) if auth_method == "credentials" else None
    cli_calls = []

    def run_gcloud(*args, **kwargs):
        cli_calls.append(args)
        block()
        return SimpleNamespace(stdout="refreshed-token\n")

    monkeypatch.setattr("esperanto.providers.vertex_auth.subprocess.run", run_gcloud)
    async with _provider(monkeypatch, "llm", credentials) as (model, requests):
        entered = 0

        async def call():
            nonlocal entered
            entered += 1
            return await _invoke(model, "llm")

        loop = asyncio.get_running_loop()
        timer.start()
        try:
            with patch.object(
                loop, "run_in_executor", wraps=loop.run_in_executor
            ) as submit:
                tasks = [asyncio.create_task(call()) for _ in range(20)]
                while not started.is_set() and not release.is_set():
                    await asyncio.sleep(0.005)
                overlapped = (
                    entered == 20
                    and started.is_set()
                    and not release.is_set()
                    and all(not task.done() for task in tasks)
                )
        finally:
            release.set()
            timer.cancel()
        results = await asyncio.wait_for(asyncio.gather(*tasks), 5)

    assert overlapped
    assert submit.call_count == 1
    assert results == ["ok"] * 20
    assert len(requests) == 20
    assert {request.headers["authorization"] for request in requests} == {
        "Bearer refreshed-token"
    }
    if credentials is not None:
        assert credentials.refresh_calls == 1
        assert not cli_calls
    else:
        assert len(cli_calls) == 1


async def test_cancelled_waiters_do_not_cancel_shared_refresh():
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def block():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)

    model = _Dummy()
    model._credentials = _Credentials(block)
    first = asyncio.create_task(model._aget_access_token())
    try:
        await asyncio.wait_for(started.wait(), 2)
        second = asyncio.create_task(model._aget_access_token())
        survivor = asyncio.create_task(model._aget_access_token())
        await asyncio.sleep(0)
        for task in (first, second):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        release.set()
    assert await asyncio.wait_for(survivor, 2) == "refreshed-token"
    assert model._credentials.refresh_calls == 1


@pytest.mark.parametrize("owner", ["sync", "other_loop"])
async def test_refresh_failure_shared_then_retried(owner):
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def fail_once():
        if credentials.refresh_calls == 1:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            raise ValueError("transient error")

    model = _Dummy()
    credentials = model._credentials = _Credentials(fail_once)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if owner == "sync":
            other = pool.submit(model._get_access_token)
        else:
            other = pool.submit(asyncio.run, model._aget_access_token())
        try:
            await asyncio.wait_for(started.wait(), 2)
            waiter = asyncio.create_task(model._aget_access_token())
            await asyncio.sleep(0)
        finally:
            release.set()
        results = await asyncio.wait_for(
            asyncio.gather(waiter, asyncio.wrap_future(other), return_exceptions=True),
            2,
        )
        for result in results:
            assert isinstance(result, RuntimeError)
            assert "transient error" in str(result)
    assert credentials.refresh_calls == 1
    assert await model._aget_access_token() == "refreshed-token"
    assert credentials.refresh_calls == 2


async def test_sync_caller_can_run_refresh_before_queued_worker():
    model = _Dummy()
    model._credentials = _Credentials()
    loop = asyncio.get_running_loop()
    # Hold the executor job in the queue until the synchronous call returns.
    with patch.object(loop, "run_in_executor") as submit:
        waiter = asyncio.create_task(model._aget_access_token())
        await asyncio.sleep(0)
        _, run, *args = submit.call_args.args
    with ThreadPoolExecutor(max_workers=1) as pool:
        sync = pool.submit(model._get_access_token)
        try:
            assert sync.result(timeout=2) == "refreshed-token"
        finally:
            run(*args)
    assert await asyncio.wait_for(waiter, 2) == "refreshed-token"
    assert model._credentials.refresh_calls == 1


async def test_refresh_submission_failure_allows_retry():
    model = _Dummy()
    model._credentials = _Credentials()
    with patch.object(
        asyncio.get_running_loop(),
        "run_in_executor",
        side_effect=RuntimeError("closed"),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            await model._aget_access_token()
    assert await asyncio.wait_for(model._aget_access_token(), 2) == "refreshed-token"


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


@pytest.mark.parametrize("first", ["sync", "async"])
async def test_sync_and_async_calls_share_refresh(monkeypatch, first):
    started = threading.Event()
    release = threading.Event()
    timer = threading.Timer(2.0, release.set)

    def block():
        started.set()
        assert release.wait(3)

    credentials = _Credentials(block)
    async with _provider(monkeypatch, "llm", credentials) as (model, requests):
        loop = asyncio.get_running_loop()
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            patch.object(loop, "run_in_executor", wraps=loop.run_in_executor) as submit,
        ):
            timer.start()
            if first == "sync":
                sync_result = pool.submit(model._get_access_token)
                while not started.is_set() and not release.is_set():
                    await asyncio.sleep(0.005)
                async_result = asyncio.create_task(_invoke(model, "llm"))
            else:
                async_result = asyncio.create_task(_invoke(model, "llm"))
                while not started.is_set() and not release.is_set():
                    await asyncio.sleep(0.005)
                sync_result = pool.submit(model._get_access_token)
            try:
                await asyncio.sleep(0.1)
                overlapped = (
                    started.is_set()
                    and not release.is_set()
                    and not sync_result.done()
                    and not async_result.done()
                )
            finally:
                release.set()
                timer.cancel()
            assert await asyncio.wait_for(async_result, 5) == "ok"
            assert sync_result.result(timeout=3) == "refreshed-token"
    assert overlapped
    assert submit.call_count == (0 if first == "sync" else 1)
    assert credentials.refresh_calls == 1
    assert len(requests) == 1


@pytest.mark.parametrize("modality", ["llm", "embedding", "tts"])
@pytest.mark.parametrize("auth_method", ["credentials", "gcloud"])
async def test_valid_cache_does_not_offload(monkeypatch, modality, auth_method):
    credentials = _Credentials() if auth_method == "credentials" else None
    if credentials is not None:
        credentials.valid = True
        credentials.token = "warm-token"
    async with _provider(monkeypatch, modality, credentials) as (model, requests):
        if credentials is None:
            model._access_token = "warm-token"
            model._token_expiry = time.time() + 3600
        with patch.object(
            asyncio.get_running_loop(),
            "run_in_executor",
            side_effect=AssertionError("unexpected offload"),
        ):
            await _invoke(model, modality)
    assert requests[0].headers["authorization"] == "Bearer warm-token"


@pytest.mark.parametrize("auth_method", ["credentials", "gcloud"])
async def test_expired_cache_refreshes_in_worker(monkeypatch, auth_method):
    credentials = _Credentials() if auth_method == "credentials" else None
    if credentials is not None:
        credentials.token = "old-token"
    with patch(
        "esperanto.providers.vertex_auth.subprocess.run",
        return_value=SimpleNamespace(stdout="refreshed-token\n"),
    ):
        async with _provider(monkeypatch, "llm", credentials) as (model, requests):
            if credentials is None:
                model._access_token = "old-token"
                model._token_expiry = time.time() + 299
            loop = asyncio.get_running_loop()
            with patch.object(
                loop, "run_in_executor", wraps=loop.run_in_executor
            ) as offload:
                assert await _invoke(model, "llm") == "ok"
                offload.assert_called_once()
    assert requests[0].headers["authorization"] == "Bearer refreshed-token"


async def test_contended_valid_cache_does_not_block_event_loop(monkeypatch):
    credentials = _Credentials()
    credentials.valid = True
    credentials.token = "warm-token"
    started = threading.Event()
    release = threading.Event()
    timer = threading.Timer(2.0, release.set)
    async with _provider(monkeypatch, "llm", credentials) as (model, requests):
        lock = model._get_token_lock()

        def hold_lock():
            with lock:
                started.set()
                release.wait(3)

        with ThreadPoolExecutor(max_workers=1) as pool:
            holder = pool.submit(hold_lock)
            assert started.wait(1)
            timer.start()
            task = asyncio.create_task(_invoke(model, "llm"))
            try:
                await asyncio.sleep(0.1)
                observed_waiting = not release.is_set() and not task.done()
            finally:
                release.set()
                timer.cancel()
            assert await asyncio.wait_for(task, 5) == "ok"
            holder.result(timeout=3)
    assert observed_waiting
    assert credentials.refresh_calls == 0
    assert requests[0].headers["authorization"] == "Bearer warm-token"


async def test_contended_lock_initialization_does_not_block_event_loop(monkeypatch):
    init_lock = threading.Lock()
    monkeypatch.setattr(vertex_auth, "_TOKEN_LOCK_INIT", init_lock)
    credentials = _Credentials()
    credentials.valid = True
    credentials.token = "warm-token"
    model = _Dummy()
    model._credentials = credentials
    started = threading.Event()
    release = threading.Event()

    def hold_init_lock():
        with init_lock:
            started.set()
            release.wait(2)

    with ThreadPoolExecutor(max_workers=1) as pool:
        holder = pool.submit(hold_init_lock)
        assert started.wait(1)
        task = asyncio.create_task(model._aget_access_token())
        try:
            await asyncio.sleep(0.1)
            observed_waiting = not release.is_set() and not task.done()
        finally:
            release.set()
        assert await asyncio.wait_for(task, 5) == "warm-token"
        holder.result(timeout=3)
    assert observed_waiting


async def test_embedding_batches_and_empty_input(monkeypatch):
    credentials = _Credentials()
    async with _provider(monkeypatch, "embedding", credentials) as (model, requests):
        assert await model.aembed([]) == []
        assert not requests
        assert credentials.refresh_calls == 0
        assert await model.aembed(["a", "b", "c", "d", "e"]) == [[0.1]] * 5
    assert credentials.refresh_calls == 1
    assert len(requests) == 3
    assert [len(json.loads(request.content)["instances"]) for request in requests] == [
        2,
        2,
        1,
    ]
    assert all(
        request.headers["authorization"] == "Bearer refreshed-token"
        for request in requests
    )


async def test_embedding_refreshes_token_between_batches(monkeypatch):
    credentials = _Credentials()
    credentials.valid = True
    credentials.token = "initial-token"

    async def expire_token(response):
        credentials.valid = False

    async with _provider(monkeypatch, "embedding", credentials) as (model, requests):
        model.async_client.event_hooks["response"].append(expire_token)
        assert await model.aembed(["a", "b", "c"]) == [[0.1]] * 3
    assert [request.headers["authorization"] for request in requests] == [
        "Bearer initial-token",
        "Bearer refreshed-token",
    ]
    assert credentials.refresh_calls == 1


async def test_llm_streaming_uses_async_auth(monkeypatch):
    credentials = _Credentials()
    async with _provider(monkeypatch, "llm", credentials) as (model, requests):
        chunks = await _invoke(model, "llm", stream=True)
    assert len(chunks) == 1
    assert chunks[0].choices[0].delta.content == "ok"
    assert credentials.refresh_calls == 1
    assert requests[0].headers["authorization"] == "Bearer refreshed-token"


async def test_failed_refresh_can_recover_on_same_provider(monkeypatch):
    attempts = []

    def refresh():
        attempts.append(None)
        if len(attempts) == 1:
            raise OSError("refresh offline")

    credentials = _Credentials(refresh)
    async with _provider(monkeypatch, "llm", credentials) as (model, requests):
        with pytest.raises(RuntimeError, match="refresh offline"):
            await _invoke(model, "llm")
        assert not requests
        assert await _invoke(model, "llm") == "ok"
    assert credentials.refresh_calls == 2
    assert len(requests) == 1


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


@pytest.mark.parametrize("modality", ["llm", "embedding", "tts"])
@pytest.mark.parametrize("quota", ["quota-project", "", None])
async def test_vertex_quota_project_from_credentials(monkeypatch, modality, quota):
    credentials = _Credentials()
    credentials.quota_project_id = quota
    async with _provider(monkeypatch, modality, credentials) as (model, requests):
        if modality == "tts":
            model.generate_speech("hello", "en-US-Standard-A")
        elif modality == "embedding":
            model.embed(["hello"])
        else:
            model.chat_complete([{"role": "user", "content": "hello"}])
        await _invoke(model, modality)
        assert len(requests) == 2
        for request in requests:
            assert request.headers.get("x-goog-user-project") == (quota or None)


@pytest.mark.parametrize("modality", ["llm", "embedding", "tts"])
@pytest.mark.parametrize(
    ("env_value", "expected"),
    [("quota-project", "quota-project"), ("", None), ("   ", None), (None, None)],
)
async def test_vertex_quota_project_from_env_in_gcloud_fallback(
    monkeypatch, modality, env_value, expected
):
    if env_value is None:
        monkeypatch.delenv("GOOGLE_CLOUD_QUOTA_PROJECT", raising=False)
    else:
        monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", env_value)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "google.auth":
            raise ImportError("no google.auth")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(
        "esperanto.providers.vertex_auth.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="cli-token\n", stderr=""
        ),
    )
    async with _provider(monkeypatch, modality, None) as (model, requests):
        if modality == "tts":
            model.generate_speech("hello", "en-US-Standard-A")
        elif modality == "embedding":
            model.embed(["hello"])
        else:
            model.chat_complete([{"role": "user", "content": "hello"}])
        await _invoke(model, modality)
        assert len(requests) == 2
        for request in requests:
            assert request.headers.get("x-goog-user-project") == expected


@pytest.mark.parametrize("modality", ["llm", "embedding", "tts"])
async def test_vertex_credentials_without_quota_project_ignore_env(
    monkeypatch, modality
):
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "env-quota")
    credentials = _Credentials()
    credentials.quota_project_id = None
    async with _provider(monkeypatch, modality, credentials) as (model, requests):
        if modality == "tts":
            model.generate_speech("hello", "en-US-Standard-A")
        elif modality == "embedding":
            model.embed(["hello"])
        else:
            model.chat_complete([{"role": "user", "content": "hello"}])
        await _invoke(model, modality)
        assert len(requests) == 2
        for request in requests:
            assert request.headers.get("x-goog-user-project") is None
