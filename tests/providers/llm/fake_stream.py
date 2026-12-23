"""Fake HTTP transport for streaming tests.

The transport serves a response body in parts and records how many parts it
handed over, so a test can assert that a chunk reached the caller before the
server finished, without sleeps or wall-clock checks. It also counts closes,
so a test can assert the response was released when the caller stopped early.
"""

import json
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import httpx


class RecordingByteStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Response body that yields ``parts`` one at a time and records progress."""

    def __init__(self, parts: Sequence[bytes]):
        self.parts = list(parts)
        self.sent = 0
        self.closed = 0

    @property
    def finished(self) -> bool:
        return self.sent == len(self.parts)

    def __iter__(self) -> Iterator[bytes]:
        for part in self.parts:
            self.sent += 1
            yield part

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            self.sent += 1
            yield part

    def close(self) -> None:
        self.closed += 1

    async def aclose(self) -> None:
        self.closed += 1


@dataclass
class FakeStreamServer:
    """Serves one streaming response per request and records the requests."""

    parts: Sequence[bytes]
    status_code: int = 200
    content_type: str = "text/event-stream"
    requests: List[httpx.Request] = field(default_factory=list)
    streams: List[RecordingByteStream] = field(default_factory=list)
    # Responses served before the default one, in order: (status, parts, content type).
    queued: List[Tuple[int, Sequence[bytes], str]] = field(default_factory=list)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.queued:
            status_code, parts, content_type = self.queued.pop(0)
        else:
            status_code, parts, content_type = self.status_code, self.parts, self.content_type
        stream = RecordingByteStream(parts)
        self.streams.append(stream)
        return httpx.Response(
            status_code,
            headers={"content-type": content_type},
            stream=stream,
        )

    @property
    def stream(self) -> RecordingByteStream:
        assert self.streams, "no request was sent"
        return self.streams[-1]

    @property
    def request(self) -> httpx.Request:
        assert self.requests, "no request was sent"
        return self.requests[-1]

    @property
    def payload(self) -> Dict[str, Any]:
        return json.loads(self.request.content)


def serve(
    model: Any,
    parts: Sequence[Union[bytes, str]],
    *,
    status_code: int = 200,
    content_type: str = "text/event-stream",
) -> FakeStreamServer:
    """Point ``model``'s sync and async clients at a fake streaming server."""
    server = FakeStreamServer(
        [p.encode() if isinstance(p, str) else p for p in parts],
        status_code=status_code,
        content_type=content_type,
    )
    transport = httpx.MockTransport(server.handler)
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)
    return server


def split_at(data: bytes, offset: int) -> List[bytes]:
    """Split ``data`` into two network reads at ``offset``."""
    return [data[:offset], data[offset:]]


# --- Wire formats -----------------------------------------------------------


def sse(data: Dict[str, Any], event: Optional[str] = None, newline: str = "\n") -> bytes:
    lines = []
    if event:
        lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, ensure_ascii=False)}")
    return (newline.join(lines) + newline + newline).encode()


SSE_DONE = b"data: [DONE]\n\n"


def openai_events(texts: Sequence[str], newline: str = "\n") -> List[bytes]:
    """OpenAI chat-completions SSE: one event per text, then ``[DONE]``."""
    events = [
        sse(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": None}],
            },
            newline=newline,
        )
        for t in texts
    ]
    events.append(
        sse(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
            newline=newline,
        )
    )
    events.append(f"data: [DONE]{newline}{newline}".encode())
    return events


def anthropic_events(texts: Sequence[str], newline: str = "\n") -> List[bytes]:
    """Anthropic Messages SSE with ``event:`` lines."""
    events = [
        sse(
            {
                "type": "message_start",
                "message": {"id": "msg_stream_1", "type": "message", "role": "assistant", "content": []},
            },
            event="message_start",
            newline=newline,
        ),
        sse(
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            event="content_block_start",
            newline=newline,
        ),
    ]
    events += [
        sse(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}},
            event="content_block_delta",
            newline=newline,
        )
        for t in texts
    ]
    events += [
        sse({"type": "content_block_stop", "index": 0}, event="content_block_stop", newline=newline),
        sse(
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
            event="message_delta",
            newline=newline,
        ),
        sse({"type": "message_stop"}, event="message_stop", newline=newline),
    ]
    return events


def cohere_events(texts: Sequence[str], newline: str = "\n") -> List[bytes]:
    """Cohere v2 chat SSE."""
    events = [
        sse(
            {"type": "message-start", "id": "cohere-stream-1", "delta": {"message": {"role": "assistant"}}},
            event="message-start",
            newline=newline,
        ),
        sse({"type": "content-start", "index": 0}, event="content-start", newline=newline),
    ]
    events += [
        sse(
            {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": t}}}},
            event="content-delta",
            newline=newline,
        )
        for t in texts
    ]
    events += [
        sse({"type": "content-end", "index": 0}, event="content-end", newline=newline),
        sse(
            {"type": "message-end", "delta": {"finish_reason": "COMPLETE"}},
            event="message-end",
            newline=newline,
        ),
    ]
    return events


def gemini_events(texts: Sequence[str], newline: str = "\r\n") -> List[bytes]:
    """Gemini ``streamGenerateContent?alt=sse`` (Google AI and Vertex)."""
    events = [
        sse(
            {"candidates": [{"content": {"role": "model", "parts": [{"text": t}]}, "index": 0}]},
            newline=newline,
        )
        for t in texts
    ]
    events.append(
        sse(
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0}
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3},
            },
            newline=newline,
        )
    )
    return events


def ollama_events(texts: Sequence[str]) -> List[bytes]:
    """Ollama ``/api/chat`` NDJSON."""
    lines = [
        json.dumps(
            {
                "model": "test-model",
                "created_at": "2026-01-01T00:00:00Z",
                "message": {"role": "assistant", "content": t},
                "done": False,
            },
            ensure_ascii=False,
        ).encode()
        + b"\n"
        for t in texts
    ]
    lines.append(
        json.dumps(
            {
                "model": "test-model",
                "created_at": "2026-01-01T00:00:00Z",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
            }
        ).encode()
        + b"\n"
    )
    return lines


def texts_of(chunks: Sequence[Any]) -> List[str]:
    """The non-empty text deltas of a list of chunks."""
    return [
        c.choices[0].delta.content
        for c in chunks
        if c.choices and c.choices[0].delta and c.choices[0].delta.content
    ]
