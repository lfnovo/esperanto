"""Segments without times, across every provider that maps segments."""

import io
import warnings
from unittest.mock import AsyncMock, Mock

import pytest

from esperanto.providers.stt.azure import AzureSpeechToTextModel
from esperanto.providers.stt.deepgram import DeepgramSpeechToTextModel
from esperanto.providers.stt.groq import GroqSpeechToTextModel
from esperanto.providers.stt.mistral import MistralSpeechToTextModel
from esperanto.providers.stt.openai import OpenAISpeechToTextModel
from esperanto.providers.stt.openai_compatible import (
    OpenAICompatibleSpeechToTextModel,
)
from esperanto.providers.stt.openrouter import OpenRouterSpeechToTextModel

GOOD = {"start": 0, "end": 1.5}


def _azure():
    return AzureSpeechToTextModel(
        api_key="test-key",
        model_name="whisper-1",
        config={
            "azure_endpoint": "https://example.openai.azure.com",
            "api_version": "2024-06-01",
        },
    )


PROVIDERS = {
    "openai": lambda: OpenAISpeechToTextModel(api_key="test-key"),
    "groq": lambda: GroqSpeechToTextModel(api_key="test-key"),
    "azure": _azure,
    "openai-compatible": lambda: OpenAICompatibleSpeechToTextModel(
        base_url="http://localhost:8000"
    ),
    "mistral": lambda: MistralSpeechToTextModel(api_key="test-key"),
    "openrouter": lambda: OpenRouterSpeechToTextModel(api_key="test-key"),
    "deepgram": lambda: DeepgramSpeechToTextModel(api_key="test-key"),
}


def _payload(provider, times):
    if provider == "deepgram":
        return {
            "results": {
                "channels": [{"alternatives": [{"transcript": "Hello there"}]}],
                "utterances": [{"transcript": "Hello", **t} for t in times],
            }
        }
    return {"text": "Hello there", "segments": [{"text": "Hello", **t} for t in times]}


async def _transcribe(provider, times, use_async):
    model = PROVIDERS[provider]()
    raw = Mock(status_code=200)
    raw.json.return_value = _payload(provider, times)
    model.client, model.async_client = Mock(), AsyncMock()
    model.client.post.return_value = raw
    model.async_client.post.return_value = raw
    if use_async:
        return await model.atranscribe(io.BytesIO(b"audio"))
    return model.transcribe(io.BytesIO(b"audio"))


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    "bad",
    [{"start": None, "end": None}, {"start": 1.5, "end": None}, {"end": 2.0}, {}],
)
async def test_segment_without_times_keeps_the_text(provider, use_async, bad):
    with pytest.warns(UserWarning, match=f"{provider} returned segments without"):
        response = await _transcribe(provider, [GOOD, bad], use_async)

    assert response.text == "Hello there"
    assert response.segments is None


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("times, expected", [([GOOD], [(0.0, 1.5)]), ([], None)])
async def test_zero_start_and_no_segments_do_not_warn(
    provider, use_async, times, expected
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = await _transcribe(provider, times, use_async)

    segments = response.segments
    assert (segments and [(s.start, s.end) for s in segments]) == expected
