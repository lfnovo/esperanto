"""Streaming conformance across LLM providers, with HTTP faked at the transport.

Every provider must:
- yield the first chunk before the server has sent the whole body;
- parse an event split across two network reads;
- raise the same RuntimeError as the non-streaming path on a 4xx, from the call;
- raise the provider's message when an event reports an error mid-stream;
- close the response when the caller stops early or never iterates;
- raise when the stream closes before its final event (#529).
"""

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import httpx
import pytest

from esperanto import AIFactory
from esperanto.providers.llm.anthropic import AnthropicLanguageModel
from esperanto.providers.llm.azure import AzureLanguageModel
from esperanto.providers.llm.cohere import CohereLanguageModel
from esperanto.providers.llm.google import GoogleLanguageModel
from esperanto.providers.llm.groq import GroqLanguageModel
from esperanto.providers.llm.mistral import MistralLanguageModel
from esperanto.providers.llm.ollama import OllamaLanguageModel
from esperanto.providers.llm.openai import OpenAILanguageModel
from esperanto.providers.llm.openai_compatible import OpenAICompatibleLanguageModel
from esperanto.providers.llm.openrouter import OpenRouterLanguageModel
from esperanto.providers.llm.perplexity import PerplexityLanguageModel
from esperanto.providers.llm.streaming import (
    STREAM_DONE,
    aiter_sse_events,
    iter_ndjson_events,
    iter_sse_events,
)
from esperanto.providers.llm.vertex import VertexLanguageModel

from .fake_stream import (
    SSE_DONE,
    RecordingByteStream,
    anthropic_events,
    cohere_events,
    gemini_events,
    ollama_events,
    openai_events,
    serve,
    split_at,
    sse,
    texts_of,
)

MESSAGES = [{"role": "user", "content": "hi"}]
TEXTS = ["olá ☃", "two", "three"]


class OfflineVertex(VertexLanguageModel):
    """Vertex with authentication stubbed out, so no credentials are looked up."""

    def _load_credentials(self) -> None:
        self._credentials = None

    def _get_headers(self):
        return {"Authorization": "Bearer test-token", "Content-Type": "application/json"}

    async def _aget_headers(self):
        return self._get_headers()


def _ollama_events(texts, newline="\n"):
    return [line.replace(b"\n", newline.encode()) for line in ollama_events(texts)]


@dataclass
class Case:
    id: str
    make: Callable[[], Any]
    events: Callable[..., List[bytes]]
    content_type: str = "text/event-stream"
    error_body: bytes = b'{"error": {"message": "Invalid API key"}}'
    # An event that reports a failure after the stream started.
    error_event: bytes = b'data: {"error": {"message": "Overloaded"}}\n\n'


CASES = [
    Case("openai", lambda: OpenAILanguageModel(api_key="k", model_name="gpt-4o"), openai_events),
    Case(
        "openai-compatible",
        lambda: OpenAICompatibleLanguageModel(api_key="k", base_url="http://127.0.0.1:1/v1", model_name="m"),
        openai_events,
    ),
    Case("deepseek", lambda: AIFactory.create_language("deepseek", "deepseek-chat", config={"api_key": "k"}), openai_events),
    Case("xai", lambda: AIFactory.create_language("xai", "grok-4", config={"api_key": "k"}), openai_events),
    Case("openrouter", lambda: OpenRouterLanguageModel(api_key="k"), openai_events),
    Case("groq", lambda: GroqLanguageModel(api_key="k"), openai_events),
    Case("mistral", lambda: MistralLanguageModel(api_key="k"), openai_events),
    Case("perplexity", lambda: PerplexityLanguageModel(api_key="k"), openai_events),
    Case(
        "azure",
        lambda: AzureLanguageModel(
            api_key="k",
            base_url="https://res.openai.azure.com",
            model_name="dep",
            config={"api_version": "2024-10-21"},
        ),
        openai_events,
    ),
    Case(
        "anthropic",
        lambda: AnthropicLanguageModel(api_key="k", model_name="claude-sonnet-4-5"),
        anthropic_events,
        error_body=b'{"type": "error", "error": {"type": "authentication_error", "message": "Invalid API key"}}',
        error_event=sse(
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            event="error",
        ),
    ),
    Case(
        "cohere",
        lambda: CohereLanguageModel(api_key="k"),
        cohere_events,
        error_body=b'{"message": "Invalid API key"}',
        error_event=sse(
            {"type": "message-end", "delta": {"finish_reason": "ERROR", "error": "Overloaded"}},
            event="message-end",
        ),
    ),
    Case(
        "google",
        lambda: GoogleLanguageModel(api_key="k", model_name="gemini-2.5-flash"),
        gemini_events,
    ),
    Case(
        "vertex",
        lambda: OfflineVertex(model_name="gemini-2.5-flash", vertex_project="p"),
        gemini_events,
    ),
    Case(
        "ollama",
        lambda: OllamaLanguageModel(model_name="gemma3", base_url="http://127.0.0.1:11434"),
        _ollama_events,
        content_type="application/x-ndjson",
        error_body=b'{"error": "Invalid API key"}',
        error_event=b'{"error": "Overloaded"}\n',
    ),
]


@pytest.fixture(params=CASES, ids=[c.id for c in CASES])
def case(request) -> Case:
    return request.param


# --- Incremental delivery ----------------------------------------------------


def test_first_chunk_arrives_before_the_body_ends(case: Case):
    model = case.make()
    server = serve(model, case.events(TEXTS), content_type=case.content_type)

    stream = model.chat_complete(MESSAGES, stream=True)
    assert len(server.requests) == 1  # sent by the call...
    assert server.stream.sent == 0  # ...but the body is only read on iteration

    first = next(stream)
    assert texts_of([first]) == [TEXTS[0]]
    assert not server.stream.finished

    rest = list(stream)
    assert texts_of([first, *rest]) == TEXTS
    assert server.stream.finished
    assert server.stream.closed == 1


async def test_first_chunk_arrives_before_the_body_ends_async(case: Case):
    model = case.make()
    server = serve(model, case.events(TEXTS), content_type=case.content_type)

    stream = await model.achat_complete(MESSAGES, stream=True)
    assert len(server.requests) == 1
    assert server.stream.sent == 0

    first = await stream.__anext__()
    assert texts_of([first]) == [TEXTS[0]]
    assert not server.stream.finished

    rest = [chunk async for chunk in stream]
    assert texts_of([first, *rest]) == TEXTS
    assert server.stream.finished
    assert server.stream.closed == 1


# --- Early exit --------------------------------------------------------------


def test_closing_early_closes_the_response(case: Case):
    model = case.make()
    server = serve(model, case.events(TEXTS), content_type=case.content_type)

    stream = model.chat_complete(MESSAGES, stream=True)
    next(stream)
    stream.close()

    assert server.stream.closed == 1
    assert not server.stream.finished


async def test_closing_early_closes_the_response_async(case: Case):
    model = case.make()
    server = serve(model, case.events(TEXTS), content_type=case.content_type)

    stream = await model.achat_complete(MESSAGES, stream=True)
    await stream.__anext__()
    await stream.aclose()

    assert server.stream.closed == 1
    assert not server.stream.finished


def test_closing_a_never_iterated_stream_closes_the_response(case: Case):
    model = case.make()
    server = serve(model, case.events(TEXTS), content_type=case.content_type)

    stream = model.chat_complete(MESSAGES, stream=True)
    assert server.stream.closed == 0
    stream.close()

    assert server.stream.closed == 1
    assert server.stream.sent == 0


async def test_closing_a_never_iterated_stream_closes_the_response_async(case: Case):
    model = case.make()
    server = serve(model, case.events(TEXTS), content_type=case.content_type)

    stream = await model.achat_complete(MESSAGES, stream=True)
    assert server.stream.closed == 0
    await stream.aclose()

    assert server.stream.closed == 1
    assert server.stream.sent == 0


# --- HTTP errors -------------------------------------------------------------
# Errors must raise from the call, not on the first iteration: callers wrap the
# call in try/except, and D-023 protects that contract.


def _non_streaming_error(case: Case) -> str:
    model = case.make()
    serve(model, [case.error_body], status_code=401, content_type="application/json")
    with pytest.raises(RuntimeError) as exc:
        model.chat_complete(MESSAGES, stream=False)
    return str(exc.value)


def test_http_error_raises_from_the_call(case: Case):
    expected = _non_streaming_error(case)
    assert "Invalid API key" in expected

    model = case.make()
    server = serve(model, [case.error_body], status_code=401, content_type="application/json")
    with pytest.raises(RuntimeError) as exc:
        model.chat_complete(MESSAGES, stream=True)
    assert str(exc.value) == expected
    assert server.stream.closed == 1


async def test_http_error_raises_from_the_call_async(case: Case):
    expected = _non_streaming_error(case)

    model = case.make()
    server = serve(model, [case.error_body], status_code=401, content_type="application/json")
    with pytest.raises(RuntimeError) as exc:
        await model.achat_complete(MESSAGES, stream=True)
    assert str(exc.value) == expected
    assert server.stream.closed == 1


# --- Errors after the stream started --------------------------------------------
# The status is already 200, so a missed error event makes a cut answer look
# like a complete one (D-002).


def _events_up_to(case: Case, text: str) -> List[bytes]:
    events = case.events([text])
    return events[: next(i for i, e in enumerate(events) if text.encode() in e) + 1]


def _stream_error_prefix(case: Case) -> str:
    return _non_streaming_error(case).replace("Invalid API key", "")


def test_error_event_raises_after_the_chunks_before_it(case: Case):
    model = case.make()
    parts = [*_events_up_to(case, "Hi"), case.error_event, *case.events(["late"])]
    server = serve(model, parts, content_type=case.content_type)

    received = []
    with pytest.raises(RuntimeError) as exc:
        for chunk in model.chat_complete(MESSAGES, stream=True):
            received.append(chunk)

    assert texts_of(received) == ["Hi"]
    assert str(exc.value) == f"{_stream_error_prefix(case)}Overloaded"
    assert server.stream.closed == 1


async def test_error_event_raises_after_the_chunks_before_it_async(case: Case):
    model = case.make()
    parts = [*_events_up_to(case, "Hi"), case.error_event, *case.events(["late"])]
    server = serve(model, parts, content_type=case.content_type)

    received = []
    with pytest.raises(RuntimeError) as exc:
        async for chunk in await model.achat_complete(MESSAGES, stream=True):
            received.append(chunk)

    assert texts_of(received) == ["Hi"]
    assert str(exc.value) == f"{_stream_error_prefix(case)}Overloaded"
    assert server.stream.closed == 1


@pytest.mark.parametrize("empty", [None, "", {}], ids=["null", "blank", "object"])
def test_empty_error_field_is_not_a_failure(case: Case, empty: Any):
    def with_error(event: bytes) -> bytes:
        start = event.find(b"{")
        if start < 0 or b"[DONE]" in event:
            return event
        data = {**json.loads(event[start:]), "error": empty}
        return event[:start] + json.dumps(data).encode() + b"\n\n"

    model = case.make()
    serve(model, [with_error(e) for e in case.events(TEXTS)], content_type=case.content_type)
    assert texts_of(list(model.chat_complete(MESSAGES, stream=True))) == TEXTS


@pytest.mark.parametrize(
    "error, expected",
    [
        ({"code": 1, "message": None}, '{"code": 1, "message": null}'),
        ({"message": " "}, '{"message": " "}'),
        (["bad"], '["bad"]'),
        ({"message": "x" * 1001}, "x" * 1000 + "... (1001 characters in total)"),
    ],
    ids=["null-message", "blank-message", "list", "over-limit"],
)
def test_error_event_without_a_plain_message_is_shown(error: Any, expected: str):
    model = OpenAILanguageModel(api_key="k", model_name="gpt-4o")
    serve(model, [sse({"error": error})])
    with pytest.raises(RuntimeError) as exc:
        list(model.chat_complete(MESSAGES, stream=True))
    assert str(exc.value) == f"OpenAI API error: {expected}"


async def _collect(model: Any, mode: str, received: List[Any]) -> None:
    if mode == "sync":
        for chunk in model.chat_complete(MESSAGES, stream=True):
            received.append(chunk)
    else:
        async for chunk in await model.achat_complete(MESSAGES, stream=True):
            received.append(chunk)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("finish_reason", ["ERROR", "TIMEOUT"])
async def test_cohere_failed_generation_without_a_message_raises(mode: str, finish_reason: str):
    model = CohereLanguageModel(api_key="k")
    serve(model, [sse({"type": "message-end", "delta": {"finish_reason": finish_reason}})])
    expected = f"^Cohere API error: the generation stopped with {finish_reason}$"
    with pytest.raises(RuntimeError, match=expected):
        await _collect(model, mode, [])


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_groq_error_inside_a_chunk_raises(mode: str):
    model = GroqLanguageModel(api_key="k")
    last = json.loads(openai_events([])[0].split(b"data: ", 1)[1])
    serve(model, [*openai_events(["Hi"])[:1], sse({**last, "x_groq": {"error": "Overloaded"}})])
    received: List[Any] = []
    with pytest.raises(RuntimeError, match="^Groq API error: Overloaded$"):
        await _collect(model, mode, received)
    assert texts_of(received) == ["Hi"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "body",
    [b"", b'{"message": "boom"}', b"<html></html>", b"data: [DONE]\n\n"],
    ids=["empty", "json", "html", "done"],
)
async def test_stream_without_any_event_raises(case: Case, mode: str, body: bytes):
    if case.id == "ollama" and body.startswith(b"{"):
        pytest.skip("a JSON line is an event in NDJSON")
    model = case.make()
    server = serve(model, [body], content_type=case.content_type)
    expected = f"{_stream_error_prefix(case)}the stream ended without any event"
    with pytest.raises(RuntimeError) as exc:
        await _collect(model, mode, [])
    assert str(exc.value) == expected
    assert server.stream.closed == 1


# --- A stream cut before its final event (#529) ------------------------------
# A clean close is not a complete answer: the caller would take a partial
# answer for a complete one (D-002). The final event is a chunk with a
# finish_reason, or [DONE] on SSE.


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_stream_cut_before_its_final_event_raises(case: Case, mode: str):
    model = case.make()
    server = serve(model, _events_up_to(case, "Hi"), content_type=case.content_type)
    received: List[Any] = []
    with pytest.raises(RuntimeError) as exc:
        await _collect(model, mode, received)
    assert texts_of(received) == ["Hi"]  # raised after the chunks that came
    assert all(c.choices[0].finish_reason is None for c in received if c.choices)
    assert str(exc.value) == f"{_stream_error_prefix(case)}the stream ended before its final event"
    assert server.stream.closed == 1


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_stream_cut_mid_event_raises(case: Case, mode: str):
    events = case.events(TEXTS)
    last_text = max(i for i, e in enumerate(events) if TEXTS[-1].encode() in e)
    final = events[last_text + 1]
    model = case.make()
    serve(model, [*events[: last_text + 1], final[: len(final) // 2]], content_type=case.content_type)
    received: List[Any] = []
    with pytest.raises(RuntimeError, match="the stream ended before its final event$"):
        await _collect(model, mode, received)
    assert texts_of(received) == TEXTS


# The OpenAI format ends with a finish_reason chunk and then [DONE]. Gateways
# and compatible servers do not all forward both, so either one is enough.
OPENAI_FORMAT_CASES = [c for c in CASES if c.events is openai_events]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("openai_case", OPENAI_FORMAT_CASES, ids=[c.id for c in OPENAI_FORMAT_CASES])
async def test_finish_reason_without_done_is_complete(openai_case: Case, mode: str):
    events = openai_events(TEXTS)
    assert events[-1] == b"data: [DONE]\n\n"
    model = openai_case.make()
    serve(model, events[:-1])
    received: List[Any] = []
    await _collect(model, mode, received)
    assert texts_of(received) == TEXTS
    assert received[-1].choices[0].finish_reason == "stop"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("openai_case", OPENAI_FORMAT_CASES, ids=[c.id for c in OPENAI_FORMAT_CASES])
async def test_done_without_finish_reason_is_complete(openai_case: Case, mode: str):
    events = openai_events(TEXTS)
    model = openai_case.make()
    serve(model, [*events[:-2], events[-1]])  # no finish_reason chunk
    received: List[Any] = []
    await _collect(model, mode, received)
    assert texts_of(received) == TEXTS


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("finish_reason", [None, ""], ids=["null", "blank"])
async def test_empty_finish_reason_is_not_final(mode: str, finish_reason: Any):
    model = OpenAILanguageModel(api_key="k", model_name="gpt-4o")
    last = json.loads(openai_events([])[0].split(b"data: ", 1)[1])
    last["choices"][0]["finish_reason"] = finish_reason
    serve(model, [*openai_events(["Hi"])[:1], sse(last)])
    with pytest.raises(RuntimeError, match="^OpenAI API error: the stream ended before its final event$"):
        await _collect(model, mode, [])


def _choice_event(index: int, text: str, finish_reason: Any = None) -> bytes:
    event = json.loads(openai_events([text])[0].split(b"data: ", 1)[1])
    event["choices"][0].update(index=index, finish_reason=finish_reason)
    return sse(event)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "ending, complete",
    [
        ([], False),
        ([_choice_event(1, "", "stop")], True),
        ([SSE_DONE], True),
    ],
    ids=["cut", "all-finished", "done"],
)
async def test_every_choice_has_to_finish(mode: str, ending: List[bytes], complete: bool):
    """``extra_body`` can ask for several choices; one that ends does not end the others."""
    model = OpenAICompatibleLanguageModel(
        api_key="k", base_url="http://127.0.0.1:1234/v1", model_name="m", config={"extra_body": {"n": 2}}
    )
    events = [_choice_event(0, "A"), _choice_event(1, "B"), _choice_event(0, "", "stop"), _choice_event(1, "C")]
    server = serve(model, [*events, *ending])
    received: List[Any] = []
    if complete:
        await _collect(model, mode, received)
    else:
        with pytest.raises(RuntimeError, match="the stream ended before its final event$"):
            await _collect(model, mode, received)
    assert server.payload["n"] == 2
    assert texts_of(received) == ["A", "B", "C"]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_ollama_thinking_cut_before_done_raises(mode: str):
    """The case in #529: reasoning chunks, then a clean close without done."""
    model = OllamaLanguageModel(model_name="qwen3", base_url="http://127.0.0.1:11434")
    thinking = [
        json.dumps(
            {"model": "qwen3", "message": {"role": "assistant", "content": "", "thinking": t}, "done": False}
        ).encode()
        + b"\n"
        for t in ["Let me", " think"]
    ]
    serve(model, thinking, content_type="application/x-ndjson")
    received: List[Any] = []
    with pytest.raises(RuntimeError, match="^Ollama API error: the stream ended before its final event$"):
        await _collect(model, mode, received)
    assert all(c.choices[0].finish_reason is None for c in received)


# --- Events split across network reads ----------------------------------------

# One representative provider per wire format; the parser is shared, so this
# checks the format, not the provider.
SPLIT_CASES = [c for c in CASES if c.id in {"openai", "azure", "anthropic", "cohere", "google", "ollama"}]


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("split_case", SPLIT_CASES, ids=[c.id for c in SPLIT_CASES])
def test_event_split_across_reads_is_parsed(split_case: Case, newline: str):
    events = split_case.events(TEXTS, newline=newline)
    target = next(i for i, e in enumerate(events) if TEXTS[0].encode() in e)
    event = events[target]
    for offset in range(1, len(event)):
        model = split_case.make()
        parts = events[:target] + split_at(event, offset) + events[target + 1 :]
        serve(model, parts, content_type=split_case.content_type)
        chunks = list(model.chat_complete(MESSAGES, stream=True))
        assert texts_of(chunks) == TEXTS, f"split at byte {offset}"


@pytest.mark.parametrize("split_case", SPLIT_CASES, ids=[c.id for c in SPLIT_CASES])
async def test_event_split_across_reads_is_parsed_async(split_case: Case):
    events = split_case.events(TEXTS)
    target = next(i for i, e in enumerate(events) if TEXTS[0].encode() in e)
    event = events[target]
    for offset in range(1, len(event)):
        model = split_case.make()
        parts = events[:target] + split_at(event, offset) + events[target + 1 :]
        serve(model, parts, content_type=split_case.content_type)
        stream = await model.achat_complete(MESSAGES, stream=True)
        chunks = [c async for c in stream]
        assert texts_of(chunks) == TEXTS, f"split at byte {offset}"


# --- Parser details ---------------------------------------------------------


def _response(body: bytes) -> httpx.Response:
    return httpx.Response(200, content=body)


@pytest.mark.parametrize(
    "body, expected",
    [
        (b'data: {"a": 1}\n\n', [{"a": 1}]),
        (b'data:{"a": 1}\n\n', [{"a": 1}]),  # no space after the colon
        (b'data: {"a":\ndata: 1}\n\n', [{"a": 1}]),  # multi-line data
        (b': keep-alive\n\nevent: x\nid: 3\ndata: {"a": 1}\n\n', [{"a": 1}]),
        (b'data: {"a": 1}\n\ndata: [DONE]\n\ndata: {"b": 2}\n\n', [{"a": 1}, STREAM_DONE]),
        (b'data: not json\n\ndata: [1]\n\ndata: {"a": 1}\n\n', [{"a": 1}]),
        (b'data: {"a": 1}', [{"a": 1}]),  # no trailing blank line
        # no blank line between events
        (b'data: {"a": 1}\ndata: {"b":\ndata: 2}\ndata: [DONE]\ndata: {"c": 3}\n', [{"a": 1}, {"b": 2}, STREAM_DONE]),
        (b'data: {"a": 1}\n\ndata: [DONE]', [{"a": 1}, STREAM_DONE]),  # [DONE] without a line end
        (b'data: {"a": 1}\r\n\r\ndata: {"b": 2}\r\n\r\n', [{"a": 1}, {"b": 2}]),
    ],
)
def test_sse_parser(body: bytes, expected: List[Dict[str, Any]]):
    assert list(iter_sse_events(_response(body))) == expected


async def test_sse_parser_ignores_one_leading_bom():
    body = b'\xef\xbb\xbfdata: {"n": 1}\n\ndata: {"n": 2}\n\n'
    for offset in range(len(body)):
        parts = split_at(body, offset)
        sync_response = httpx.Response(200, stream=RecordingByteStream(parts))
        assert list(iter_sse_events(sync_response)) == [{"n": 1}, {"n": 2}], f"split at byte {offset}"
        async_response = httpx.Response(200, stream=RecordingByteStream(parts))
        events = [event async for event in aiter_sse_events(async_response)]
        assert events == [{"n": 1}, {"n": 2}], f"split at byte {offset}"


async def test_events_without_a_blank_line_arrive_one_by_one():
    parts = [b'data: {"a": 1}\n', b'data: {"b": 2}\n', b"data: [DONE]\n"]
    sync_stream = RecordingByteStream(parts)
    assert next(iter_sse_events(httpx.Response(200, stream=sync_stream))) == {"a": 1}
    assert sync_stream.sent == 1
    async_stream = RecordingByteStream(parts)
    events = aiter_sse_events(httpx.Response(200, stream=async_stream))
    assert await events.__anext__() == {"a": 1}
    assert async_stream.sent == 1
    assert [event async for event in events] == [{"b": 2}, STREAM_DONE]


async def test_sse_parser_async():
    body = b'data: {"a": 1}\n\ndata: [DONE]\n\n'
    assert [e async for e in aiter_sse_events(_response(body))] == [{"a": 1}, STREAM_DONE]


@pytest.mark.parametrize("body", [b"data: [DONE]", b"data: [DONE]\n\n"], ids=["unterminated", "terminated"])
async def test_sse_parser_reports_done_once(body: bytes):
    """[DONE] is reported once, by identity, whether or not its line ends."""
    events = list(iter_sse_events(_response(body)))
    assert len(events) == 1 and events[0] is STREAM_DONE
    events = [e async for e in aiter_sse_events(_response(body))]
    assert len(events) == 1 and events[0] is STREAM_DONE


def test_a_server_event_that_looks_like_done_is_not_done():
    events = list(iter_sse_events(_response(b'data: {"[DONE]": true}\n\n')))
    assert events == [{"[DONE]": True}]
    assert events[0] is not STREAM_DONE


def test_ndjson_parser():
    body = b'{"a": 1}\n\nnot json\n{"b": 2}'
    assert list(iter_ndjson_events(_response(body))) == [{"a": 1}, {"b": 2}]


# --- Non-2xx statuses that _handle_error lets through ---------------------------


def test_redirect_status_raises_from_the_call(case: Case):
    model = case.make()
    server = serve(model, [b""], status_code=302, content_type="text/html")
    with pytest.raises(RuntimeError, match="HTTP 302"):
        model.chat_complete(MESSAGES, stream=True)
    assert server.stream.closed == 1


async def test_redirect_status_raises_from_the_call_async(case: Case):
    model = case.make()
    server = serve(model, [b""], status_code=302, content_type="text/html")
    with pytest.raises(RuntimeError, match="HTTP 302"):
        await model.achat_complete(MESSAGES, stream=True)
    assert server.stream.closed == 1


# --- OpenAI-compatible response_format fallback --------------------------------

_RESPONSE_FORMAT_REJECTION = (
    b'{"error": {"message": "\'response_format.type\' must be \'json_schema\' or \'text\'"}}'
)


def _json_mode_model() -> OpenAICompatibleLanguageModel:
    return OpenAICompatibleLanguageModel(
        api_key="k",
        base_url="http://127.0.0.1:1/v1",
        model_name="m",
        structured={"type": "json_object"},
    )


def test_openai_compatible_stream_retries_without_response_format():
    model = _json_mode_model()
    server = serve(model, openai_events(TEXTS))
    server.queued.append((400, [_RESPONSE_FORMAT_REJECTION], "application/json"))

    chunks = list(model.chat_complete(MESSAGES, stream=True))

    assert texts_of(chunks) == TEXTS
    assert [("response_format" in json.loads(r.content)) for r in server.requests] == [True, False]
    assert model._response_format_unsupported is True
    assert all(stream.closed == 1 for stream in server.streams)


async def test_openai_compatible_stream_retries_without_response_format_async():
    model = _json_mode_model()
    server = serve(model, openai_events(TEXTS))
    server.queued.append((400, [_RESPONSE_FORMAT_REJECTION], "application/json"))

    stream = await model.achat_complete(MESSAGES, stream=True)
    chunks = [chunk async for chunk in stream]

    assert texts_of(chunks) == TEXTS
    assert [("response_format" in json.loads(r.content)) for r in server.requests] == [True, False]


def test_openai_compatible_stream_does_not_retry_other_errors():
    model = _json_mode_model()
    server = serve(model, [b'{"error": {"message": "Invalid API key"}}'], status_code=401,
                   content_type="application/json")
    with pytest.raises(RuntimeError, match="Invalid API key"):
        list(model.chat_complete(MESSAGES, stream=True))
    assert len(server.requests) == 1


# --- One id per stream, even when the server id arrives late --------------------


def test_gemini_id_does_not_change_after_first_chunk():
    model = GoogleLanguageModel(api_key="k", model_name="gemini-2.5-flash")
    events = gemini_events(["a", "b"])
    late = json.loads(events[1].split(b"data: ", 1)[1])
    late["responseId"] = "late-id"
    events[1] = sse(late, newline="\r\n")
    serve(model, events)

    chunks = list(model.chat_complete(MESSAGES, stream=True))

    assert len(chunks) == 3
    assert len({chunk.id for chunk in chunks}) == 1
    assert chunks[0].id != "late-id"


def test_gemini_uses_response_id_sent_with_first_chunk():
    model = GoogleLanguageModel(api_key="k", model_name="gemini-2.5-flash")
    events = gemini_events(["a", "b"])
    first = json.loads(events[0].split(b"data: ", 1)[1])
    first["responseId"] = "resp-1"
    events[0] = sse(first, newline="\r\n")
    serve(model, events)

    chunks = list(model.chat_complete(MESSAGES, stream=True))

    assert {chunk.id for chunk in chunks} == {"resp-1"}


# --- Vertex authentication errors -----------------------------------------------


class UnauthenticatedVertex(OfflineVertex):
    def _get_headers(self):
        raise RuntimeError("refresh offline")


def test_vertex_credential_error_raises_from_the_call():
    model = UnauthenticatedVertex(model_name="gemini-2.5-flash", vertex_project="p")
    server = serve(model, gemini_events(TEXTS))
    with pytest.raises(RuntimeError, match="refresh offline"):
        model.chat_complete(MESSAGES, stream=True)
    assert server.requests == []


async def test_vertex_credential_error_raises_from_the_call_async():
    model = UnauthenticatedVertex(model_name="gemini-2.5-flash", vertex_project="p")
    server = serve(model, gemini_events(TEXTS))
    with pytest.raises(RuntimeError, match="refresh offline"):
        await model.achat_complete(MESSAGES, stream=True)
    assert server.requests == []


# --- Line endings -------------------------------------------------------------

# str.splitlines() (and httpx iter_lines()) break on these, but they are valid
# unescaped inside a JSON string, and SSE lines end only at CR, LF or CRLF.
UNICODE_SEPARATORS = ["\u2028", "\u2029", "\x85"]


@pytest.mark.parametrize("separator", UNICODE_SEPARATORS, ids=ascii)
async def test_unicode_line_separators_inside_text_are_kept(case: Case, separator: str):
    texts = [f"A{separator}B", "C"]
    model = case.make()
    serve(model, case.events(texts), content_type=case.content_type)

    assert texts_of(list(model.chat_complete(MESSAGES, stream=True))) == texts
    stream = await model.achat_complete(MESSAGES, stream=True)
    assert texts_of([chunk async for chunk in stream]) == texts


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
async def test_sse_line_endings_at_every_split(newline: str):
    body = newline.join(['data: {"a":', "data: 1}", "", 'data: {"b": 2}', "", ""]).encode()
    for offset in range(1, len(body)):
        parts = split_at(body, offset)
        expected = [{"a": 1}, {"b": 2}]
        sync_response = httpx.Response(200, stream=RecordingByteStream(parts))
        assert list(iter_sse_events(sync_response)) == expected, f"split at byte {offset}"
        async_response = httpx.Response(200, stream=RecordingByteStream(parts))
        events = [event async for event in aiter_sse_events(async_response)]
        assert events == expected, f"split at byte {offset}"
