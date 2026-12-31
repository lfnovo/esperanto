"""Connection utilities for Esperanto providers."""

import json
import logging
import sys
import threading
import warnings
from abc import ABC
from inspect import getattr_static
from typing import Any, ClassVar, Mapping

import httpx

from .ssl import SSLMixin
from .timeout import TimeoutMixin

logger = logging.getLogger(__name__)

# Where providers put the message in an error body.
_ERROR_MESSAGE_PATHS = (
    ("error", "message"),
    ("detail", "message"),
    ("message",),
    ("detail",),
    ("err_msg",),  # Deepgram
    ("base_resp", "status_msg"),  # MiniMax
)
_MAX_ERROR_BODY_CHARS = 1000


def read_error_reason(response: httpx.Response) -> str:
    """Return the reason an API gave for an error response.

    That is the body's message field when there is exactly one. Any other body
    is returned as it is after the HTTP status, cut at ``_MAX_ERROR_BODY_CHARS``,
    so an unknown or ambiguous format never hides the reason.
    """
    try:
        body = response.json()
    except Exception:  # an error handler must not fail on the body
        body = None

    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, str):
            # Beside other fields, a plain "error" is often only a code or a
            # status phrase, and the reason is in one of the others.
            messages = [error] if len(body) == 1 else []
        else:
            values = [_get_path(body, path) for path in _ERROR_MESSAGE_PATHS]
            messages = [value for value in values if isinstance(value, str)]
        messages = [message for message in messages if message.strip()]
        if len(messages) == 1:
            return messages[0]

    status = f"HTTP {response.status_code}"
    text = response.text
    if not text.strip():
        return status
    return f"{status}: {_shorten(text)}"


def api_error(message: str, status_code: int | None = None) -> RuntimeError:
    """Build a ``RuntimeError`` that carries the HTTP status of a 4xx or 5xx.

    Without such a status the error has no ``status_code`` attribute, so a
    caller never reads one that no server sent.
    """
    error = RuntimeError(message)
    if status_code is not None and 400 <= status_code <= 599:
        error.status_code = status_code  # type: ignore[attr-defined]
    return error


def wrap_error(message: str, cause: Exception) -> RuntimeError:
    """Build the error that replaces ``cause``, keeping its ``status_code``.

    Use it wherever a provider catches an API error and raises another one:
    the caller only receives the last one.
    """
    status_code = getattr(cause, "status_code", None)
    return api_error(message, status_code if isinstance(status_code, int) else None)


def read_stream_error(event: Mapping[str, Any]) -> str | None:
    """Return the reason when a stream event reports a failure, else ``None``.

    After a 200 the server can only report a failure inside the stream, in an
    ``error`` field: an object with ``message`` in most APIs, plain text in
    Ollama. A null or empty ``error`` on a normal chunk is not a failure.
    """
    error = event.get("error")
    if not error:
        return None
    message = error.get("message") if isinstance(error, dict) else error
    if isinstance(message, str) and message.strip():
        return _shorten(message)
    return _shorten(json.dumps(error, ensure_ascii=False))


def _shorten(text: str) -> str:
    if len(text) <= _MAX_ERROR_BODY_CHARS:
        return text
    return f"{text[:_MAX_ERROR_BODY_CHARS]}... ({len(text)} characters in total)"


def _get_path(body: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(body, dict):
            return None
        body = body.get(key)
    return body


class _DefaultConfig(dict[str, Any]):
    """Distinguish an omitted _config from an explicit empty dict during 2.x."""


def _warn_private_config(instance: object) -> None:
    """Warn at the user call site, skipping provider and dataclass constructors."""
    state = vars(instance)
    if "_config" not in state or isinstance(state["_config"], _DefaultConfig):
        return

    _warn_deprecated_config(
        "The ignored _config= argument is deprecated and will be removed in 3.0. "
        "Use config= to pass provider options."
    )


def _warn_deprecated_config(message: str) -> None:
    """Attribute a configuration warning to the caller of the factory or provider."""
    frame = sys._getframe(1)
    stacklevel = 2
    while frame.f_back is not None:
        module = frame.f_globals.get("__name__", "")
        generated_init = frame.f_code.co_filename == "<string>" and frame.f_code.co_name == "__init__"
        if not (module.startswith("esperanto.") or generated_init):
            break
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel)


class HttpConnectionMixin(TimeoutMixin, SSLMixin, ABC):
    """Mixin providing HTTP connection functionality.

    This mixin provides a standardized way to configure HTTP connections across all Esperanto providers.

    This mixin already provides timeout and SSL configuration functionality as httpx client relies on `_get_timeout` and `_get_ssl_verify` methods.

    Proxy configuration is handled automatically by httpx via the standard environment variables:
    HTTP_PROXY, HTTPS_PROXY, and NO_PROXY.

    The `_create_http_clients` method should be used with classes that have:
    - client: httpx.Client and async_client: httpx.AsyncClient attributes
    - Provider-specific __post_init__() that calls super().__post_init__()
    """

    CLIENT_CONFIG_KEYS: ClassVar[frozenset[str]] = frozenset({"timeout", "verify_ssl", "ssl_ca_bundle"})

    # What an API error message starts with, such as "OpenAI API error".
    # A provider that does not set it gets its provider name.
    _ERROR_PREFIX: ClassVar[str | None] = None

    # Shared by every provider, so a new one cannot forget to show the reason.
    _error_reason = staticmethod(read_error_reason)

    def _handle_error(self, response: httpx.Response) -> None:
        """Raise ``RuntimeError`` with the provider's reason for a 4xx or 5xx."""
        if response.status_code >= 400:
            raise self._api_error(self._error_reason(response), response.status_code)

    def _api_error(self, reason: str, status_code: int | None = None) -> RuntimeError:
        """Build the error for a failure the API reported, naming the provider.

        Pass ``status_code`` only when the API answered with it. A failure
        reported inside a 200, such as a stream event, has none.
        """
        prefix = self._ERROR_PREFIX or f"{getattr(self, 'provider', 'Provider')} API error"
        return api_error(f"{prefix}: {reason}", status_code)

    def _http_client_lock(self) -> threading.RLock:
        # setdefault also supports providers whose construction failed before
        # _create_http_clients and concurrent first access to a new instance.
        return self.__dict__.setdefault("_http_client_lock_value", threading.RLock())

    @property
    def client(self) -> httpx.Client:
        """Return the sync client, creating it only when first needed."""
        with self._http_client_lock():
            client = self.__dict__.get("_client")
            if client is None:
                client = httpx.Client(timeout=self._get_timeout(), verify=self._get_ssl_verify())
                self.__dict__["_client"] = client
            return client

    @client.setter
    def client(self, value: httpx.Client | None) -> None:
        with self._http_client_lock():
            self.__dict__["_client"] = value

    @client.deleter
    def client(self) -> None:
        with self._http_client_lock():
            self.__dict__.pop("_client", None)

    @property
    def async_client(self) -> httpx.AsyncClient:
        """Return the async client, creating it only when first needed."""
        with self._http_client_lock():
            client = self.__dict__.get("_async_client")
            if client is None:
                client = httpx.AsyncClient(timeout=self._get_timeout(), verify=self._get_ssl_verify())
                self.__dict__["_async_client"] = client
            return client

    @async_client.setter
    def async_client(self, value: httpx.AsyncClient | None) -> None:
        with self._http_client_lock():
            self.__dict__["_async_client"] = value

    @async_client.deleter
    def async_client(self) -> None:
        with self._http_client_lock():
            self.__dict__.pop("_async_client", None)

    def _apply_config_attributes(self, config: Mapping[str, Any]) -> None:
        """Apply public instance data only. Other options remain available in _config."""
        data = vars(self)
        for key, value in config.items():
            if not isinstance(key, str) or key.startswith("_") or key == "config" or key not in data:
                logger.debug("Skipping config attribute %r", key)
                continue
            # Inspect the class directly so even a shadowed descriptor is safe.
            member = getattr_static(type(self), key, None)
            if callable(data[key]) or hasattr(type(member), "__get__") or hasattr(type(member), "__set__"):
                logger.debug("Skipping config attribute %r", key)
                continue
            setattr(self, key, value)

    def _create_http_clients(self) -> None:
        """Initialize client state; clients are built with current settings on use.

        The timeout and SSL settings apply only to clients created here. A client
        the user assigns to ``client`` or ``async_client`` keeps its own.

        Proxy configuration is handled automatically by httpx via
        HTTP_PROXY, HTTPS_PROXY, and NO_PROXY environment variables.

        Call this method in provider's __post_init__ after setting up
        API keys and base URLs.
        """
        # Strip trailing slashes from base_url to avoid double-slash in URL paths
        base_url = getattr(self, "base_url", None)
        if base_url:
            self.base_url = base_url.rstrip("/")

        with self._http_client_lock():
            self.__dict__["_client"] = None
            self.__dict__["_async_client"] = None

    def _create_langchain_http_clients(self) -> tuple[httpx.Client, httpx.AsyncClient]:
        """Return the independent HTTP clients shared by this model's LangChain conversions.

        These clients are not closed with the Esperanto model, so LangChain
        models can continue to use them after the provider is closed.

        Proxy configuration is handled automatically by httpx via environment variables.

        Returns:
            Tuple of (sync_client, async_client) for use with LangChain.
        """
        with self._http_client_lock():
            clients = self.__dict__.get("_langchain_http_clients")
            if clients is None:
                timeout = self._get_timeout()
                verify = self._get_ssl_verify()
                sync_client = httpx.Client(timeout=timeout, verify=verify)
                try:
                    async_client = httpx.AsyncClient(timeout=timeout, verify=verify)
                except BaseException:
                    sync_client.close()
                    raise
                clients = (sync_client, async_client)
                self.__dict__["_langchain_http_clients"] = clients
            return clients

    def close(self) -> None:
        """Close the sync client and warn if an async client still needs closing."""
        with self._http_client_lock():
            client = self.__dict__.get("_client")
            async_client = self.__dict__.get("_async_client")
            try:
                if client is not None and not client.is_closed:
                    client.close()
            finally:
                if async_client is not None and not async_client.is_closed:
                    warnings.warn(
                        "The async HTTP client is still open; use await aclose() or async with.",
                        ResourceWarning,
                        stacklevel=2,
                    )

    async def aclose(self) -> None:
        """Close both clients that have been created, without creating new ones."""
        with self._http_client_lock():
            client = self.__dict__.get("_client")
            async_client = self.__dict__.get("_async_client")
        try:
            if async_client is not None and not async_client.is_closed:
                await async_client.aclose()
        finally:
            if client is not None and not client.is_closed:
                client.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close()

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit with cleanup."""
        await self.aclose()

    def __del__(self):
        """Clean up HTTP clients on object destruction."""
        # Only handle sync client cleanup in destructor
        try:
            if (
                hasattr(self, "close")
                and callable(self.close)
            ):
                self.close()
        except Exception:
            pass  # Ignore cleanup errors
