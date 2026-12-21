"""Connection utilities for Esperanto providers."""

import logging
import sys
import warnings
from abc import ABC
from inspect import getattr_static
from typing import Any, ClassVar, Mapping

import httpx

from .ssl import SSLMixin
from .timeout import TimeoutMixin

logger = logging.getLogger(__name__)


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

    # Type annotations only; the actual instances are assigned by
    # _create_http_clients() during each provider's __post_init__.
    client: httpx.Client
    async_client: httpx.AsyncClient

    CLIENT_CONFIG_KEYS: ClassVar[frozenset[str]] = frozenset({"timeout", "verify_ssl", "ssl_ca_bundle"})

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
        """Create HTTP clients with configured timeout and SSL settings.

        Proxy configuration is handled automatically by httpx via
        HTTP_PROXY, HTTPS_PROXY, and NO_PROXY environment variables.

        Call this method in provider's __post_init__ after setting up
        API keys and base URLs.
        """
        # Strip trailing slashes from base_url to avoid double-slash in URL paths
        base_url = getattr(self, "base_url", None)
        if base_url:
            self.base_url = base_url.rstrip("/")

        timeout = self._get_timeout()
        verify = self._get_ssl_verify()
        self.client = httpx.Client(timeout=timeout, verify=verify)
        self.async_client = httpx.AsyncClient(timeout=timeout, verify=verify)

    def _create_langchain_http_clients(self) -> tuple[httpx.Client, httpx.AsyncClient]:
        """Create new HTTP clients for LangChain integration.

        Creates fresh httpx clients with the same configuration (timeout, SSL)
        as the provider's clients. This ensures LangChain has its own clients that
        won't be closed when the Esperanto model is garbage collected.

        Proxy configuration is handled automatically by httpx via environment variables.

        Returns:
            Tuple of (sync_client, async_client) for use with LangChain.
        """
        timeout = self._get_timeout()
        verify = self._get_ssl_verify()
        return (
            httpx.Client(timeout=timeout, verify=verify),
            httpx.AsyncClient(timeout=timeout, verify=verify),
        )

    def close(self):
        """Explicitly close HTTP clients."""
        try:
            if (
                hasattr(self, "client")
                and self.client is not None
                and not self.client.is_closed
            ):
                self.client.close()
        except Exception:
            pass  # Ignore cleanup errors

    async def aclose(self):
        """Asynchronously close HTTP clients."""
        try:
            if (
                hasattr(self, "async_client")
                and self.async_client is not None
                and not self.async_client.is_closed
            ):
                await self.async_client.aclose()
        except Exception:
            pass  # Ignore cleanup errors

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
