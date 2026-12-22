"""Wire-format parsers for streaming chat responses.

The parsers read ``response.iter_lines()`` / ``aiter_lines()``, which buffer
partial lines across network reads, so an event split over two reads is
parsed once it is complete. ``LanguageModel._stream_post`` and
``_astream_post`` open the HTTP stream and feed it to one of these parsers.
"""

import json
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional

import httpx

_DONE = "[DONE]"


def _sse_line(line: str, data_lines: List[str]) -> Optional[str]:
    """Feed one SSE line; return the event's data when a blank line ends it."""
    if not line:
        if not data_lines:
            return None
        data = "\n".join(data_lines)
        data_lines.clear()
        return data
    if line.startswith(":"):
        return None  # comment / keep-alive
    name, _, value = line.partition(":")
    if name == "data":
        data_lines.append(value[1:] if value.startswith(" ") else value)
    return None


def _decode(data: str) -> Optional[Dict[str, Any]]:
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def iter_sse_events(response: httpx.Response) -> Generator[Dict[str, Any], None, None]:
    """Yield each JSON ``data:`` payload of an SSE stream until ``[DONE]``.

    Multi-line ``data:`` fields are joined, ``event:``/``id:`` fields and
    comments are ignored (every supported API repeats the event type in the
    JSON), and payloads that are not JSON objects are skipped.
    """
    data_lines: List[str] = []
    for line in response.iter_lines():
        data = _sse_line(line, data_lines)
        if data is None:
            continue
        if data.strip() == _DONE:
            return
        event = _decode(data)
        if event is not None:
            yield event
    if data_lines:  # stream ended without the final blank line
        data = "\n".join(data_lines)
        if data.strip() != _DONE:
            event = _decode(data)
            if event is not None:
                yield event


async def aiter_sse_events(response: httpx.Response) -> AsyncGenerator[Dict[str, Any], None]:
    """Async twin of :func:`iter_sse_events`."""
    data_lines: List[str] = []
    async for line in response.aiter_lines():
        data = _sse_line(line, data_lines)
        if data is None:
            continue
        if data.strip() == _DONE:
            return
        event = _decode(data)
        if event is not None:
            yield event
    if data_lines:
        data = "\n".join(data_lines)
        if data.strip() != _DONE:
            event = _decode(data)
            if event is not None:
                yield event


def iter_ndjson_events(response: httpx.Response) -> Generator[Dict[str, Any], None, None]:
    """Yield each JSON object of a newline-delimited JSON stream."""
    for line in response.iter_lines():
        if line.strip():
            event = _decode(line)
            if event is not None:
                yield event


async def aiter_ndjson_events(response: httpx.Response) -> AsyncGenerator[Dict[str, Any], None]:
    """Async twin of :func:`iter_ndjson_events`."""
    async for line in response.aiter_lines():
        if line.strip():
            event = _decode(line)
            if event is not None:
                yield event
