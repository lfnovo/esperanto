"""Wire-format parsers for streaming chat responses.

The parsers buffer partial lines across network reads, so an event split over
two reads is parsed once it is complete. ``LanguageModel._stream_post`` and
``_astream_post`` open the HTTP stream and feed it to one of these parsers.

Lines end only at CR, LF or CRLF. Do not use ``response.iter_lines()`` here: it
follows ``str.splitlines()``, which also breaks on characters such as U+2028
that are valid unescaped inside a JSON string, and the event would be lost.
"""

import json
import re
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional

import httpx

_DONE = "[DONE]"
_LINE_END = re.compile(r"\r\n|\n|\r")

# Yielded once by the SSE readers when the server sends ``data: [DONE]``, so
# the caller knows the stream ended where it should (issue #529). Compare it by
# identity: an event that a server sends never is this object.
STREAM_DONE: Dict[str, Any] = {"[DONE]": True}


class _LineBuffer:
    """Split decoded text into lines, keeping the unfinished one for later."""

    def __init__(self) -> None:
        self._pending: List[str] = []
        self._after_cr = False

    def feed(self, text: str) -> List[str]:
        """Return the lines completed by ``text``."""
        if not text:
            return []
        if self._after_cr and text[0] == "\n":
            text = text[1:]  # second half of a CRLF split across two reads
        self._after_cr = text.endswith("\r")
        first, *rest = _LINE_END.split(text)
        self._pending.append(first)
        if not rest:
            return []
        lines = ["".join(self._pending), *rest[:-1]]
        self._pending = [rest[-1]]
        return lines

    def flush(self) -> str:
        """Return the last line when the stream ended without a terminator."""
        line = "".join(self._pending)
        self._pending = []
        return line


def _decode(data: str) -> Optional[Dict[str, Any]]:
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


class _SSEParser:
    """Incremental SSE parser shared by the sync and async readers."""

    def __init__(self) -> None:
        self.done = False
        self._started = False
        self._lines = _LineBuffer()
        self._data: List[str] = []

    def feed(self, text: str) -> List[Dict[str, Any]]:
        """Return the events completed by ``text``."""
        if text and not self._started:
            self._started = True
            text = text.removeprefix("\ufeff")  # SSE allows one leading BOM
        return self._parse(self._lines.feed(text))

    def finish(self) -> List[Dict[str, Any]]:
        """Return the last event when the final blank line is missing."""
        return self._parse([self._lines.flush(), ""])

    def _parse(self, lines: List[str]) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        for line in lines:
            if not line:
                self._data = []  # what is left here is not a JSON object
                continue
            name, _, value = line.partition(":")
            if name != "data":
                continue
            self._data.append(value[1:] if value.startswith(" ") else value)
            data = "\n".join(self._data)
            if data.strip() == _DONE:
                self.done = True
                break
            # Emit as soon as the JSON is complete, not at the blank line that
            # ends the event: some servers may leave it out, and their events
            # would be joined into invalid JSON and lost.
            event = _decode(data)
            if event is not None:
                events.append(event)
                self._data = []
        return events


def iter_sse_events(response: httpx.Response) -> Generator[Dict[str, Any], None, None]:
    """Yield each JSON ``data:`` payload of an SSE stream until ``[DONE]``.

    Multi-line ``data:`` fields are joined, ``event:``/``id:`` fields and
    comments are ignored (every supported API repeats the event type in the
    JSON), and payloads that are not JSON objects are skipped. ``[DONE]``
    itself is yielded as :data:`STREAM_DONE`, and nothing after it.
    """
    parser = _SSEParser()
    for text in response.iter_text():
        yield from parser.feed(text)
        if parser.done:
            yield STREAM_DONE
            return
    yield from parser.finish()
    if parser.done:  # ``[DONE]`` on the last line, without a line end
        yield STREAM_DONE


async def aiter_sse_events(response: httpx.Response) -> AsyncGenerator[Dict[str, Any], None]:
    """Async twin of :func:`iter_sse_events`."""
    parser = _SSEParser()
    async for text in response.aiter_text():
        for event in parser.feed(text):
            yield event
        if parser.done:
            yield STREAM_DONE
            return
    for event in parser.finish():
        yield event
    if parser.done:
        yield STREAM_DONE


def _decode_lines(lines: List[str]) -> List[Dict[str, Any]]:
    return [event for event in map(_decode, lines) if event is not None]


def iter_ndjson_events(response: httpx.Response) -> Generator[Dict[str, Any], None, None]:
    """Yield each JSON object of a newline-delimited JSON stream."""
    lines = _LineBuffer()
    for text in response.iter_text():
        yield from _decode_lines(lines.feed(text))
    yield from _decode_lines([lines.flush()])


async def aiter_ndjson_events(response: httpx.Response) -> AsyncGenerator[Dict[str, Any], None]:
    """Async twin of :func:`iter_ndjson_events`."""
    lines = _LineBuffer()
    async for text in response.aiter_text():
        for event in _decode_lines(lines.feed(text)):
            yield event
    for event in _decode_lines([lines.flush()]):
        yield event
