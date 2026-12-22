"""Pieces shared by the Gradium speech-to-text and text-to-speech providers:
endpoint resolution, error reporting and HTTP requests."""

import json
import logging
import os
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.gradium.ai/api"
BASE_URL_ENV_VAR = "GRADIUM_BASE_URL"

_SESSION_ID_HEADER = "x-gradium-session-id"


def default_base_url() -> str:
    """Base URL from ``GRADIUM_BASE_URL``, else the global endpoint."""
    return os.getenv(BASE_URL_ENV_VAR) or DEFAULT_BASE_URL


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


def request(client: httpx.Client, method: str, url: str, **kwargs: Any) -> httpx.Response:
    """Send a request and raise on failure."""
    response = client.request(method, url, **kwargs)
    check_response(response)
    return response


async def arequest(
    client: httpx.AsyncClient, method: str, url: str, **kwargs: Any
) -> httpx.Response:
    """Async version of :func:`request`."""
    response = await client.request(method, url, **kwargs)
    check_response(response)
    return response
