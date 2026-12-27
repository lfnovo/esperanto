"""config["response_format"] across the providers that send it."""

import io
from unittest.mock import AsyncMock, Mock

import pytest

from esperanto.providers.stt.azure import AzureSpeechToTextModel
from esperanto.providers.stt.groq import GroqSpeechToTextModel
from esperanto.providers.stt.openai import OpenAISpeechToTextModel
from esperanto.providers.stt.openai_compatible import (
    OpenAICompatibleSpeechToTextModel,
)
from esperanto.providers.stt.openrouter import OpenRouterSpeechToTextModel

PROVIDERS = {
    "openai": (OpenAISpeechToTextModel, {}),
    "groq": (GroqSpeechToTextModel, {}),
    "azure": (
        AzureSpeechToTextModel,
        {
            "azure_endpoint": "https://example.openai.azure.com",
            "api_version": "2024-06-01",
        },
    ),
    "openrouter": (OpenRouterSpeechToTextModel, {}),
    "openai-compatible": (
        OpenAICompatibleSpeechToTextModel,
        {"base_url": "http://localhost:8000"},
    ),
}


def _model(provider, response_format):
    cls, config = PROVIDERS[provider]
    model = cls(
        api_key="test-key",
        model_name="whisper-1",
        config={**config, "response_format": response_format},
    )
    raw = Mock(status_code=200)
    raw.json.return_value = {"text": "Hello"}
    model.client, model.async_client = Mock(), AsyncMock()
    model.client.post.return_value = raw
    model.async_client.post.return_value = raw
    return model


async def _transcribe(model, use_async):
    if use_async:
        return await model.atranscribe(io.BytesIO(b"audio"))
    return model.transcribe(io.BytesIO(b"audio"))


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("response_format", ["text", "srt", "vtt", "lrc"])
async def test_non_json_format_raises_before_the_request(
    provider, use_async, response_format
):
    model = _model(provider, response_format)

    with pytest.raises(ValueError, match=response_format):
        await _transcribe(model, use_async)

    model.client.post.assert_not_called()
    model.async_client.post.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    "response_format, sent",
    [("json", "json"), ("verbose_json", "verbose_json"), (None, "verbose_json")],
)
async def test_json_formats_are_sent(provider, use_async, response_format, sent):
    model = _model(provider, response_format)

    response = await _transcribe(model, use_async)

    client = model.async_client if use_async else model.client
    kwargs = client.post.call_args[1]
    assert (kwargs.get("data") or kwargs["json"])["response_format"] == sent
    assert response.text == "Hello"
