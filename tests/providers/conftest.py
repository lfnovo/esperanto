"""Fixtures shared by provider tests."""

from typing import List

import httpx
import pytest


class FakeGradiumHttp:
    """Stands in for Gradium's REST API behind real httpx clients.

    Answers each request with the next queued response (the last one repeats)
    and records the requests, so tests see the exact URL, headers and body a
    provider sends.
    """

    def __init__(self) -> None:
        self.responses: List[httpx.Response] = [httpx.Response(200)]
        self.requests: List[httpx.Request] = []

    def reply(self, *responses: httpx.Response) -> "FakeGradiumHttp":
        self.responses = list(responses)
        return self

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return httpx.Response(r.status_code, headers=r.headers, content=r.content)

    def install(self, model):
        transport = httpx.MockTransport(self._handle)
        model.client = httpx.Client(transport=transport)
        model.async_client = httpx.AsyncClient(transport=transport)
        return model

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]


@pytest.fixture
def gradium_env(monkeypatch):
    """A Gradium API key, the default endpoint, and no retry backoff."""
    monkeypatch.setenv("GRADIUM_API_KEY", "test-key")
    monkeypatch.delenv("GRADIUM_API", raising=False)
    monkeypatch.setattr("esperanto.providers.gradium_common._RETRY_BACKOFF_S", 0)


@pytest.fixture
def gradium_http(gradium_env) -> FakeGradiumHttp:
    return FakeGradiumHttp()
