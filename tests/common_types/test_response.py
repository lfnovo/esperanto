from enum import Enum

import pytest

from esperanto.common_types import (
    ChatCompletion,
    Choice,
    DeltaMessage,
    Message,
    StreamChoice,
)


class FinishReason(Enum):
    STOP = "stop"


@pytest.mark.parametrize(
    "choice_type, fields",
    [(Choice, {"message": Message()}), (StreamChoice, {"delta": DeltaMessage()})],
)
def test_null_finish_reason(choice_type, fields):
    choice = choice_type(index=0, finish_reason=None, **fields)
    assert choice.finish_reason is None


@pytest.mark.parametrize("reason", [FinishReason.STOP, 0])
def test_finish_reason_is_coerced_to_string(reason):
    choice = Choice(index=0, message=Message(), finish_reason=reason)
    chunk = StreamChoice(index=0, delta=DeltaMessage(), finish_reason=reason)
    assert choice.finish_reason == str(reason)
    assert chunk.finish_reason == str(reason)


def test_finish_reason_fallback_when_string_conversion_fails():
    class InvalidReason:
        def __str__(self):
            raise ValueError("Invalid reason")

    choice = Choice(index=0, message=Message(), finish_reason=InvalidReason())
    chunk = StreamChoice(index=0, delta=DeltaMessage(), finish_reason=InvalidReason())
    assert choice.finish_reason == "stop"
    assert chunk.finish_reason is None


@pytest.mark.parametrize(
    "content, expected",
    [
        ("text", "text"),
        ("", ""),
        (None, None),
        (42, "42"),
        ([{"type": "text", "text": "hi"}], "[{'type': 'text', 'text': 'hi'}]"),
    ],
)
def test_message_content_coercion_is_stable_in_2x(content, expected):
    """Strict validation is a 3.0 change (#417); 2.x output must not move."""
    data = {"role": "assistant", "content": content}
    nested = ChatCompletion.model_validate(
        {
            "id": "1",
            "created": 0,
            "model": "m",
            "provider": "p",
            "choices": [{"index": 0, "message": dict(data), "finish_reason": "stop"}],
        }
    ).choices[0].message
    for message in (Message(**data), nested):
        assert message.content == expected
        assert message.model_dump()["content"] == expected
