"""Pieces shared by the Gradium speech-to-text and text-to-speech providers:
endpoint resolution, error reporting and retried HTTP requests."""

import asyncio
import json
import logging
import os
import time
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "api.gradium.ai"
ENDPOINT_ENV_VAR = "GRADIUM_API"

_MAX_ATTEMPTS = 3
_RETRY_BACKOFF_S = 0.5
_SESSION_ID_HEADER = "x-gradium-session-id"


def base_url_for(endpoint: str) -> str:
    """REST base URL for an endpoint host such as ``eu.api.gradium.ai``."""
    if not endpoint or any(c in endpoint for c in "/?#@\\") or any(c.isspace() for c in endpoint):
        raise ValueError(
            f"Invalid Gradium endpoint {endpoint!r}: expected a host such as "
            f"{DEFAULT_ENDPOINT!r}, without scheme or path"
        )
    return f"https://{endpoint}/api"


def default_base_url() -> str:
    """Base URL from ``GRADIUM_API``, else the global endpoint."""
    return base_url_for(os.getenv(ENDPOINT_ENV_VAR) or DEFAULT_ENDPOINT)


def api_error(detail: str, request_id: Optional[str] = None) -> RuntimeError:
    suffix = f" (request_id: {request_id})" if request_id else ""
    return RuntimeError(f"Gradium API error: {detail}{suffix}")


def _error_detail(response: httpx.Response) -> str:
    # 401/403 carry JSON ({"detail": ...}); 500s carry plain text.
    body = response.text.strip()
    try:
        data = json.loads(body)
    except ValueError:
        return body
    if isinstance(data, dict) and isinstance(data.get("detail"), str):
        return data["detail"]
    return body


def check_response(response: httpx.Response) -> None:
    """Raise on anything but a 2xx.

    Redirects are not followed: they would carry the API key to whatever host
    they name, and a 3xx body must not pass for audio or a transcript.
    """
    status = response.status_code
    if 200 <= status < 300:
        return
    if 300 <= status < 400:
        logger.warning(
            "Gradium answered HTTP %d with a redirect to %r; not following it",
            status,
            response.headers.get("location"),
        )
    detail = _error_detail(response) or "no details"
    raise api_error(
        f"{detail} (HTTP {status})", response.headers.get(_SESSION_ID_HEADER)
    )


def _retryable(response: httpx.Response, attempt: int) -> bool:
    return attempt + 1 < _MAX_ATTEMPTS and response.status_code >= 500


def _log_retry(response: httpx.Response, attempt: int) -> float:
    delay = _RETRY_BACKOFF_S * 2**attempt
    logger.warning(
        "Gradium answered HTTP %d (%s); retrying in %.1fs",
        response.status_code,
        _error_detail(response)[:200],
        delay,
    )
    return delay


def request(client: httpx.Client, method: str, url: str, **kwargs: Any) -> httpx.Response:
    """Send a request, retrying safe methods on 5xx, and raise on failure."""
    attempt = 0
    response = client.request(method, url, **kwargs)
    while method.upper() in {"GET", "HEAD", "OPTIONS"} and _retryable(response, attempt):
        time.sleep(_log_retry(response, attempt))
        attempt += 1
        response = client.request(method, url, **kwargs)
    check_response(response)
    return response


async def arequest(
    client: httpx.AsyncClient, method: str, url: str, **kwargs: Any
) -> httpx.Response:
    """Async version of :func:`request`."""
    attempt = 0
    response = await client.request(method, url, **kwargs)
    while method.upper() in {"GET", "HEAD", "OPTIONS"} and _retryable(response, attempt):
        await asyncio.sleep(_log_retry(response, attempt))
        attempt += 1
        response = await client.request(method, url, **kwargs)
    check_response(response)
    return response
