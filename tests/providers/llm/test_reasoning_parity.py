"""Audit: does reasoning returned by a provider reach ``Message.thinking``?

Each case replays a provider's documented reasoning shape through a real
``httpx`` client backed by ``httpx.MockTransport``, so the provider's own
request, SSE/NDJSON parsing and normalization code runs. No network is used.

For every case the public contract is the same:

* complete message (sync and async): ``message.thinking`` holds the reasoning
  and ``message.cleaned_content`` holds only the answer;
* streaming (sync and async): concatenating ``delta.content`` gives a message
  with the same ``thinking`` and ``cleaned_content``;
* schema mode: ``message.structured`` is parsed from the answer only;
* control: the same provider without reasoning keeps ``thinking=None``.

Cases where Esperanto does not meet the contract today are marked
``xfail(strict=True)`` with the gap they document, so a fix turns them into
failures that must remove the marker. Each reason names the follow-up recorded
in the audit for #364; current support is summarized in
``docs/capabilities/llm.md`` ("Reasoning by provider").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel

from esperanto.common_types import Message
from esperanto.factory import AIFactory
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
from esperanto.providers.llm.vertex import VertexLanguageModel

REASONING = "The user asks for the capital of France. It is Paris."
# Reasoning split across stream events, as providers send it.
REASONING_PARTS = ["The user asks for the capital", " of France. It is Paris."]
ANSWER = "Paris"
ANSWER_PARTS = ["Par", "is"]
CAPITAL_JSON = '{"city": "Paris", "country": "France"}'
MESSAGES = [{"role": "user", "content": "What is the capital of France?"}]


class Capital(BaseModel):
    city: str
    country: str


# --------------------------------------------------------------------------- #
# Wire formats
# --------------------------------------------------------------------------- #


def _sse(events: List[Dict[str, Any]], done: bool = True) -> bytes:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    if done:
        body += "data: [DONE]\n\n"
    return body.encode()


def _ndjson(events: List[Dict[str, Any]]) -> bytes:
    return "".join(json.dumps(e) + "\n" for e in events).encode()


# --- OpenAI Chat Completions shape (and its reasoning extensions) ---------- #


def _oa_complete(answer: str, extra: Optional[Dict[str, Any]] = None, content: Any = None) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": answer if content is None else content}
    message.update(extra or {})
    return {
        "id": "chatcmpl-audit",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "audit-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _oa_chunk(delta: Dict[str, Any], finish: Optional[str] = None) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-audit",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "audit-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _oa_stream(reasoning_key: Optional[str]) -> List[Dict[str, Any]]:
    events = [_oa_chunk({"role": "assistant", "content": ""})]
    if reasoning_key:
        events += [_oa_chunk({reasoning_key: part, "content": ""}) for part in REASONING_PARTS]
    events += [_oa_chunk({"content": part}) for part in ANSWER_PARTS]
    events.append(_oa_chunk({}, finish="stop"))
    return events


def _oa_inline_stream() -> List[Dict[str, Any]]:
    """Reasoning written by the model inside the content as <think> tags."""
    pieces = ["<think>", *REASONING_PARTS, "</think>\n\n", *ANSWER_PARTS]
    events = [_oa_chunk({"role": "assistant", "content": ""})]
    events += [_oa_chunk({"content": p}) for p in pieces]
    events.append(_oa_chunk({}, finish="stop"))
    return events


def _oa_field(key: str) -> "Shape":
    return Shape(
        complete=lambda answer: _oa_complete(answer, {key: REASONING}),
        stream=lambda: _oa_stream(key),
    )



# --- Anthropic Messages ---------------------------------------------------- #


def _anthropic_complete(answer: str, thinking: bool) -> Dict[str, Any]:
    blocks: List[Dict[str, Any]] = []
    if thinking:
        blocks.append({"type": "thinking", "thinking": REASONING, "signature": "sig"})
    blocks.append({"type": "text", "text": answer})
    return {
        "id": "msg_audit",
        "type": "message",
        "role": "assistant",
        "model": "claude-audit",
        "content": blocks,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def _anthropic_stream(thinking: bool) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = [
        {"type": "message_start", "message": {"id": "msg_audit", "role": "assistant", "content": []}},
    ]
    index = 0
    if thinking:
        events.append({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})
        events += [
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": p}}
            for p in REASONING_PARTS
        ]
        events.append({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}})
        events.append({"type": "content_block_stop", "index": 0})
        index = 1
    events.append({"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}})
    events += [
        {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": p}}
        for p in ANSWER_PARTS
    ]
    events.append({"type": "content_block_stop", "index": index})
    events.append({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 10}})
    events.append({"type": "message_stop"})
    return events


# --- Gemini generateContent (Google AI and Vertex) ------------------------- #


def _gemini_payload(parts: List[Dict[str, Any]], finish: Optional[str]) -> Dict[str, Any]:
    candidate: Dict[str, Any] = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish:
        candidate["finishReason"] = finish
    return {
        "candidates": [candidate],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    }


def _gemini_complete(answer: str, thinking: bool) -> Dict[str, Any]:
    parts: List[Dict[str, Any]] = []
    if thinking:
        parts.append({"text": REASONING, "thought": True})
    parts.append({"text": answer})
    return _gemini_payload(parts, "STOP")


def _gemini_stream(thinking: bool) -> List[Dict[str, Any]]:
    events = []
    if thinking:
        events += [_gemini_payload([{"text": p, "thought": True}], None) for p in REASONING_PARTS]
    events += [_gemini_payload([{"text": p}], None) for p in ANSWER_PARTS[:-1]]
    events.append(_gemini_payload([{"text": ANSWER_PARTS[-1]}], "STOP"))
    return events


# --- Mistral (Magistral content chunks) ------------------------------------ #


def _mistral_thinking_chunk(text: str) -> Dict[str, Any]:
    return {"type": "thinking", "thinking": [{"type": "text", "text": text}]}


def _mistral_complete(answer: str, thinking: bool) -> Dict[str, Any]:
    if not thinking:
        return _oa_complete(answer)
    content = [_mistral_thinking_chunk(REASONING), {"type": "text", "text": answer}]
    return _oa_complete(answer, content=content)


def _mistral_stream(thinking: bool) -> List[Dict[str, Any]]:
    if not thinking:
        return _oa_stream(None)
    events = [_oa_chunk({"role": "assistant", "content": ""})]
    events += [_oa_chunk({"content": [_mistral_thinking_chunk(p)]}) for p in REASONING_PARTS]
    events += [_oa_chunk({"content": p}) for p in ANSWER_PARTS]
    events.append(_oa_chunk({}, finish="stop"))
    return events


# --- Cohere v2 chat -------------------------------------------------------- #


def _cohere_complete(answer: str, thinking: bool) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    if thinking:
        content.append({"type": "thinking", "thinking": REASONING})
    content.append({"type": "text", "text": answer})
    return {
        "id": "chat-audit",
        "message": {"role": "assistant", "content": content},
        "finish_reason": "COMPLETE",
        "usage": {"tokens": {"input_tokens": 10, "output_tokens": 5}},
    }


def _cohere_stream(thinking: bool) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = [{"type": "message-start", "id": "chat-audit", "delta": {"message": {"role": "assistant"}}}]
    index = 0
    if thinking:
        events.append({"type": "content-start", "index": 0, "delta": {"message": {"content": {"type": "thinking", "thinking": ""}}}})
        events += [
            {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"thinking": p}}}}
            for p in REASONING_PARTS
        ]
        events.append({"type": "content-end", "index": 0})
        index = 1
    events.append({"type": "content-start", "index": index, "delta": {"message": {"content": {"type": "text", "text": ""}}}})
    events += [
        {"type": "content-delta", "index": index, "delta": {"message": {"content": {"text": p}}}}
        for p in ANSWER_PARTS
    ]
    events.append({"type": "content-end", "index": index})
    events.append({"type": "message-end", "delta": {"finish_reason": "COMPLETE"}})
    return events


# --- Ollama /api/chat ------------------------------------------------------ #


def _ollama_message(content: str, thinking: Optional[str], done: bool) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    event: Dict[str, Any] = {"model": "qwen3", "created_at": "2025-01-01T00:00:00Z", "message": message, "done": done}
    if done:
        event.update(done_reason="stop", prompt_eval_count=10, eval_count=5)
    return event


def _ollama_complete(answer: str, thinking: bool) -> Dict[str, Any]:
    return _ollama_message(answer, REASONING if thinking else None, True)


def _ollama_stream(thinking: bool) -> List[Dict[str, Any]]:
    events = []
    if thinking:
        events += [_ollama_message("", p, False) for p in REASONING_PARTS]
    events += [_ollama_message(p, None, False) for p in ANSWER_PARTS]
    events.append(_ollama_message("", None, True))
    return events


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


@dataclass
class Shape:
    """How a provider returns one response: complete body and stream events."""

    complete: Callable[[str], Dict[str, Any]]
    stream: Callable[[], List[Dict[str, Any]]]
    encode: Callable[[List[Dict[str, Any]]], bytes] = _sse


@dataclass
class Case:
    id: str
    build: Callable[[], Any]
    reasoning: Shape
    control: Shape
    # Mode -> gap description; modes listed here are expected to fail today.
    gaps: Dict[str, str] = field(default_factory=dict)


OA_PLAIN = Shape(complete=lambda answer: _oa_complete(answer), stream=lambda: _oa_stream(None))
OA_INLINE = Shape(
    complete=lambda answer: _oa_complete(f"<think>{REASONING}</think>\n\n{answer}"),
    stream=_oa_inline_stream,
)


def _handler(shape: Shape, answer: str) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        body: Dict[str, Any] = {}
        if request.content:
            try:
                body = json.loads(request.content)
            except ValueError:
                body = {}
        streaming = body.get("stream") is True or "streamGenerateContent" in request.url.path
        if streaming:
            content = shape.encode(shape.stream())
            return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=shape.complete(answer))

    return handle


def _attach(model: Any, shape: Shape, answer: str = ANSWER) -> Any:
    transport = httpx.MockTransport(_handler(shape, answer))
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)
    return model


def _openai():
    return OpenAILanguageModel(api_key="k", model_name="gpt-4o")


def _azure():
    return AzureLanguageModel(
        model_name="audit-deployment",
        api_key="k",
        config={"azure_endpoint": "https://audit.openai.azure.com/", "api_version": "2024-10-21"},
    )


def _anthropic():
    return AnthropicLanguageModel(api_key="k", model_name="claude-sonnet-4-5")


def _google():
    return GoogleLanguageModel(api_key="k", model_name="gemini-2.5-flash")


def _vertex():
    with patch.object(VertexLanguageModel, "_load_credentials", lambda self: setattr(self, "_credentials", None)):
        model = VertexLanguageModel(model_name="gemini-2.5-flash", vertex_project="p", vertex_location="us-central1")
    model._get_access_token = lambda: "tok"
    return model


def _groq():
    return GroqLanguageModel(api_key="k", model_name="openai/gpt-oss-20b")


def _mistral():
    return MistralLanguageModel(api_key="k", model_name="magistral-medium-latest")


def _cohere():
    return CohereLanguageModel(api_key="k", model_name="command-a-reasoning-08-2025")


def _ollama():
    return OllamaLanguageModel(model_name="qwen3")


def _openrouter():
    return OpenRouterLanguageModel(api_key="k", model_name="deepseek/deepseek-r1")


def _perplexity():
    return PerplexityLanguageModel(api_key="k", model_name="sonar-reasoning-pro")


def _openai_compatible():
    return OpenAICompatibleLanguageModel(api_key="k", base_url="http://127.0.0.1:8000/v1", model_name="qwen3")


def _profile(name: str, model_name: str) -> Callable[[], Any]:
    return lambda: AIFactory.create_language(name, model_name, config={"api_key": "k"})


ALL_MODES = ("complete", "acomplete", "stream", "astream", "structured")
DROPPED = "reasoning is dropped: thinking=None"


def _gap(modes, reason: str) -> Dict[str, str]:
    return {m: reason for m in modes}


CASES = [
    # Chat Completions does not return reasoning text: only a control applies.
    Case("openai", _openai, reasoning=OA_PLAIN, control=OA_PLAIN),
    Case("azure", _azure, reasoning=OA_PLAIN, control=OA_PLAIN),
    # Reasoning inside the content as <think> tags.
    Case("openai-compatible-think-tags", _openai_compatible, reasoning=OA_INLINE, control=OA_PLAIN),
    Case("perplexity-think-tags", _perplexity, reasoning=OA_INLINE, control=OA_PLAIN),
    # Reasoning in a separate field.
    Case(
        "ollama-thinking",
        _ollama,
        reasoning=Shape(
            complete=lambda a: _ollama_complete(a, True), stream=lambda: _ollama_stream(True), encode=_ndjson
        ),
        control=Shape(complete=lambda a: _ollama_complete(a, False), stream=lambda: _ollama_stream(False), encode=_ndjson),
        gaps=_gap(
            ("stream", "astream"),
            "F6: each delta is wrapped and stripped in its own <think> block, so joined deltas split the reasoning",
        ),
    ),
    Case(
        "anthropic-thinking-blocks",
        _anthropic,
        reasoning=Shape(complete=lambda a: _anthropic_complete(a, True), stream=lambda: _anthropic_stream(True)),
        control=Shape(complete=lambda a: _anthropic_complete(a, False), stream=lambda: _anthropic_stream(False)),
        gaps=_gap(ALL_MODES[:4], f"F2: {DROPPED}"),
    ),
    Case(
        "google-thought-parts",
        _google,
        reasoning=Shape(complete=lambda a: _gemini_complete(a, True), stream=lambda: _gemini_stream(True)),
        control=Shape(complete=lambda a: _gemini_complete(a, False), stream=lambda: _gemini_stream(False)),
        gaps=_gap(ALL_MODES, "F3: thought parts are joined into content as answer text"),
    ),
    Case(
        "vertex-thought-parts",
        _vertex,
        reasoning=Shape(complete=lambda a: _gemini_complete(a, True), stream=lambda: _gemini_stream(True)),
        control=Shape(complete=lambda a: _gemini_complete(a, False), stream=lambda: _gemini_stream(False)),
        gaps=_gap(ALL_MODES, "F3: thought parts are joined into content as answer text"),
    ),
    Case("deepseek-reasoning_content", _profile("deepseek", "deepseek-reasoner"), reasoning=_oa_field("reasoning_content"), control=OA_PLAIN, gaps=_gap(ALL_MODES[:4], f"F1: {DROPPED}")),
    Case("xai-reasoning_content", _profile("xai", "grok-3-mini"), reasoning=_oa_field("reasoning_content"), control=OA_PLAIN, gaps=_gap(ALL_MODES[:4], f"F1: {DROPPED}")),
    Case("openai-compatible-reasoning_content", _openai_compatible, reasoning=_oa_field("reasoning_content"), control=OA_PLAIN, gaps=_gap(ALL_MODES[:4], f"F1: {DROPPED}")),
    Case("openrouter-reasoning", _openrouter, reasoning=_oa_field("reasoning"), control=OA_PLAIN, gaps=_gap(ALL_MODES[:4], f"F1: {DROPPED}")),
    Case("groq-reasoning", _groq, reasoning=_oa_field("reasoning"), control=OA_PLAIN, gaps=_gap(ALL_MODES[:4], f"F1: {DROPPED}")),
    Case(
        "mistral-thinking-chunks",
        _mistral,
        reasoning=Shape(complete=lambda a: _mistral_complete(a, True), stream=lambda: _mistral_stream(True)),
        control=Shape(complete=lambda a: _mistral_complete(a, False), stream=lambda: _mistral_stream(False)),
        gaps=_gap(ALL_MODES, "F4: the content chunk list is stringified into content"),
    ),
    Case(
        "cohere-thinking-blocks",
        _cohere,
        reasoning=Shape(complete=lambda a: _cohere_complete(a, True), stream=lambda: _cohere_stream(True)),
        control=Shape(complete=lambda a: _cohere_complete(a, False), stream=lambda: _cohere_stream(False)),
        gaps=_gap(ALL_MODES[:4], f"F5: {DROPPED}"),
    ),
]


def _params(mode: str):
    for case in CASES:
        marks = []
        if mode in case.gaps:
            marks.append(pytest.mark.xfail(strict=True, reason=f"{case.id}: {case.gaps[mode]}"))
        yield pytest.param(case, id=case.id, marks=marks)


# --------------------------------------------------------------------------- #
# Assertions
# --------------------------------------------------------------------------- #


def _expects_reasoning(case: Case) -> bool:
    return case.reasoning is not case.control


def _assert_contract(case: Case, message: Message) -> None:
    if _expects_reasoning(case):
        assert message.thinking == REASONING
    else:
        assert message.thinking is None
    assert message.cleaned_content == ANSWER


def _joined(chunks) -> Message:
    content = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    return Message(role="assistant", content=content)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", list(_params("complete")))
def test_complete_message_carries_reasoning(case: Case):
    model = _attach(case.build(), case.reasoning)
    response = model.chat_complete(MESSAGES, stream=False)
    _assert_contract(case, response.choices[0].message)


@pytest.mark.parametrize("case", list(_params("acomplete")))
async def test_async_complete_message_carries_reasoning(case: Case):
    model = _attach(case.build(), case.reasoning)
    response = await model.achat_complete(MESSAGES, stream=False)
    _assert_contract(case, response.choices[0].message)


@pytest.mark.parametrize("case", list(_params("stream")))
def test_joined_deltas_carry_reasoning(case: Case):
    model = _attach(case.build(), case.reasoning)
    chunks = list(model.chat_complete(MESSAGES, stream=True))
    _assert_contract(case, _joined(chunks))


@pytest.mark.parametrize("case", list(_params("astream")))
async def test_async_joined_deltas_carry_reasoning(case: Case):
    model = _attach(case.build(), case.reasoning)
    stream = await model.achat_complete(MESSAGES, stream=True)
    chunks = [chunk async for chunk in stream]
    _assert_contract(case, _joined(chunks))


@pytest.mark.parametrize("case", list(_params("structured")))
def test_reasoning_stays_out_of_structured_answer(case: Case):
    model = _attach(case.build(), case.reasoning, answer=CAPITAL_JSON)
    model.structured = {"type": "json_schema", "schema": Capital}
    message = model.chat_complete(MESSAGES, stream=False).choices[0].message
    assert message.structured == Capital(city="Paris", country="France")
    assert json.loads(message.cleaned_content) == {"city": "Paris", "country": "France"}


@pytest.mark.parametrize("case", [pytest.param(c, id=c.id) for c in CASES])
@pytest.mark.parametrize("mode", ["complete", "stream"])
def test_control_without_reasoning_keeps_thinking_none(case: Case, mode: str):
    model = _attach(case.build(), case.control)
    if mode == "complete":
        message = model.chat_complete(MESSAGES, stream=False).choices[0].message
    else:
        message = _joined(list(model.chat_complete(MESSAGES, stream=True)))
    assert message.thinking is None
    assert message.cleaned_content == ANSWER
