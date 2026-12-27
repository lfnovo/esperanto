from enum import Enum

import pytest

from esperanto.common_types import Choice, DeltaMessage, Message, StreamChoice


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
