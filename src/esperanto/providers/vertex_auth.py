"""Shared Google Cloud (Vertex AI) authentication for the Vertex providers.

All three Vertex modalities (language, embedding, text-to-speech) authenticate
the same way against Google Cloud. This mixin is the single implementation:
resolve credentials once (`_load_credentials`), then mint an OAuth token per
request (`_get_access_token`).

Credential resolution priority:
1. An explicit service-account key file — from a ``credentials_file`` attribute,
   or a ``credentials_file`` / ``credentials_path`` config entry (loaded as a
   service-account key).
2. Application Default Credentials (``google.auth.default``), which itself reads
   ``GOOGLE_APPLICATION_CREDENTIALS`` and supports every credential type
   (service-account keys, workload/workforce identity federation, the metadata
   server, ...).
3. The ``gcloud`` CLI (last-resort fallback in ``_get_access_token``).
"""

import asyncio
import logging
import os
import subprocess
import threading
import time
from concurrent.futures import Future
from contextvars import copy_context
from typing import Any, Optional

_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
_TOKEN_LOCK_INIT = threading.Lock()
_REFRESH_GUARD = threading.Lock()
logger = logging.getLogger(__name__)

_DEFAULT_LOCATION = "us-central1"
_MULTI_REGIONS = {"us", "eu"}


def resolve_vertex_location(location: Optional[str], default: str = _DEFAULT_LOCATION) -> str:
    """Return the given location, then ``VERTEX_LOCATION``, then the default."""
    return location or os.getenv("VERTEX_LOCATION") or default


def vertex_base_url(location: str) -> str:
    """Return the Vertex AI endpoint, version included, that serves a location.

    ``global`` and the multi-regions do not follow the regional host pattern:
    https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations
    """
    if location == "global":
        host = "aiplatform.googleapis.com"
    elif location in _MULTI_REGIONS:
        host = f"aiplatform.{location}.rep.googleapis.com"
    else:
        host = f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/v1"


class VertexAuthMixin:
    """Google Cloud auth shared across the Vertex provider modalities."""

    # Attributes the mixin reads/writes; providers may also initialize these.
    _credentials: Optional[Any] = None
    _access_token: Optional[str] = None
    _token_expiry: float = 0.0
    _adc_error: Optional[Exception] = None
    _inflight_refresh: Optional[Future[str]] = None

    def _get_token_lock(self) -> threading.Lock:
        """Return the per-instance lock used to serialize token refreshes."""
        lock = getattr(self, "_token_lock", None)
        if lock is None:
            with _TOKEN_LOCK_INIT:
                lock = getattr(self, "_token_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    self._token_lock = lock
        return lock

    def _load_credentials(self) -> None:
        """Resolve service-account / ADC credentials into ``self._credentials``.

        Sets ``self._credentials`` to a google-auth Credentials object, or
        ``None`` to signal the ``gcloud`` CLI fallback in ``_get_access_token``.
        """
        self._get_token_lock()
        self._credentials = None
        self._adc_error = None
        config = getattr(self, "_config", None) or {}
        # A key file the caller explicitly declared — treat it as a
        # service-account key. GOOGLE_APPLICATION_CREDENTIALS is deliberately NOT
        # read here: it can point at a federated/external-account config that is
        # not a service-account key, so it's left for ADC below to interpret.
        explicit_key = (
            getattr(self, "credentials_file", None)
            or config.get("credentials_file")
            or config.get("credentials_path")
        )

        if explicit_key:
            # Explicit credentials file — errors must propagate so the user
            # doesn't silently fall back to a different identity.
            try:
                from google.oauth2 import service_account
            except ImportError:
                raise ImportError(
                    "A Vertex credentials file requires the google-auth package. "
                    "Install with: uv add google-auth or pip install google-auth"
                )
            self._credentials = service_account.Credentials.from_service_account_file(
                explicit_key, scopes=_SCOPES
            )
        else:
            # Application Default Credentials — reads GOOGLE_APPLICATION_CREDENTIALS
            # itself and handles every credential type (service-account keys,
            # workload/workforce identity federation, metadata server, ...).
            # Best-effort; fall back to the gcloud CLI if unavailable.
            try:
                try:
                    import google.auth
                except ModuleNotFoundError as e:
                    if e.name in {"google", "google.auth"}:
                        self._credentials = None
                        return
                    raise

                self._credentials, _ = google.auth.default(scopes=_SCOPES)
            except Exception as e:
                self._adc_error = e
                if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
                    raise RuntimeError(
                        "Failed to load Application Default Credentials from "
                        f"GOOGLE_APPLICATION_CREDENTIALS: {e}"
                    ) from e
                logger.warning(
                    "Application Default Credentials unavailable; trying gcloud CLI: %s",
                    e,
                )
                self._credentials = None

    def _get_access_token(self) -> str:
        """Get an OAuth 2.0 access token for Google Cloud APIs."""
        refresh, owner = self._claim_refresh()
        # Never wait for an executor job here: this may be that worker, or
        # the only thread available to run it. The token lock protects I/O.
        if not owner:
            return self._read_or_refresh_token()
        try:
            token = self._read_or_refresh_token()
        except BaseException as exc:
            refresh.set_exception(exc)
            raise
        refresh.set_result(token)
        return token

    def _read_or_refresh_token(self) -> str:
        with self._get_token_lock():
            # Prefer resolved google-auth credentials (service account or ADC).
            creds = getattr(self, "_credentials", None)
            if creds is not None:
                try:
                    from google.auth.transport.requests import Request

                    if not creds.valid:
                        creds.refresh(Request())
                    return creds.token
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to refresh Vertex credentials: {e}"
                    ) from e

            current_time = time.time()

            # Cached gcloud token still valid (5-minute buffer)?
            cached = self._access_token
            if cached and current_time < (self._token_expiry - 300):
                return cached

            try:
                # Last-resort fallback: the gcloud CLI.
                result = subprocess.run(
                    ["gcloud", "auth", "application-default", "print-access-token"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self._access_token = result.stdout.strip()
                self._token_expiry = current_time + 3600  # tokens last ~1 hour
                return self._access_token
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                adc_detail = (
                    f" ADC error: {self._adc_error}." if self._adc_error else ""
                )
                error = RuntimeError(
                    "Failed to get a Vertex AI access token. Provide a service account "
                    "key via credentials_file / credentials_path or "
                    "GOOGLE_APPLICATION_CREDENTIALS, install google-auth for ADC, or "
                    f"authenticate with 'gcloud auth application-default login': {e}."
                    f"{adc_detail}"
                )
                if self._adc_error is not None:
                    raise error from self._adc_error
                raise error from e

    async def _aget_access_token(self) -> str:
        """Get a token without blocking the event loop on credential I/O."""
        lock = getattr(self, "_token_lock", None)
        if lock is not None and lock.acquire(blocking=False):
            try:
                creds = getattr(self, "_credentials", None)
                if creds is not None:
                    try:
                        if creds.valid and creds.token:
                            return creds.token
                    except Exception as e:
                        raise RuntimeError(
                            f"Failed to refresh Vertex credentials: {e}"
                        ) from e
                elif self._access_token and time.time() < self._token_expiry - 300:
                    return self._access_token
            finally:
                lock.release()
        refresh, submit = self._claim_refresh()
        if submit:
            try:
                asyncio.get_running_loop().run_in_executor(
                    None, copy_context().run, self._refresh_token, refresh
                )
            except BaseException as exc:
                refresh.set_exception(exc)
                raise
        return await asyncio.wrap_future(refresh)

    def _claim_refresh(self) -> tuple[Future[str], bool]:
        """Publish a single result per model before starting any blocking I/O."""
        with _REFRESH_GUARD:
            refresh = self._inflight_refresh
            if refresh is not None and not refresh.done():
                return refresh, False
            refresh = self._inflight_refresh = Future()
            # Cancelling an individual wrap_future must not cancel the work.
            refresh.set_running_or_notify_cancel()
            refresh.add_done_callback(self._clear_refresh)
            return refresh, True

    def _refresh_token(self, refresh: Future[str]) -> None:
        # Publish from the worker, independent of the initiating event loop.
        try:
            refresh.set_result(self._get_access_token())
        except BaseException as exc:
            refresh.set_exception(exc)

    def _clear_refresh(self, refresh: Future[str]) -> None:
        with _REFRESH_GUARD:
            if self._inflight_refresh is refresh:
                self._inflight_refresh = None

    def _auth_headers(self, token: str) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        # A resource project and the ADC quota project can differ. Never infer
        # a billing project from the provider's location or project_id.
        if self._credentials is not None:
            quota_project = getattr(self._credentials, "quota_project_id", None)
        else:
            quota_project = (os.getenv("GOOGLE_CLOUD_QUOTA_PROJECT") or "").strip()
        if isinstance(quota_project, str) and quota_project:
            headers["x-goog-user-project"] = quota_project
        return headers

    def _get_headers(self) -> dict[str, str]:
        return self._auth_headers(self._get_access_token())

    async def _aget_headers(self) -> dict[str, str]:
        """Build async request headers without blocking on token refresh."""
        return self._auth_headers(await self._aget_access_token())
