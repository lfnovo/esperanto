"""Tests for the Azure OpenAI text-to-speech provider.

Covers the classic deployment URL (unchanged) and v1 GA API mode, which is
inferred when the endpoint ends in ``/openai/v1``: the URL is versionless, the
deployment travels in the ``model`` field, and ``api_version`` is optional.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from esperanto.providers.tts.azure import AzureTextToSpeechModel

V1_ENDPOINTS = [
    "https://res.openai.azure.com/openai/v1",
    "https://res.openai.azure.com/openai/v1/",
    "https://res.services.ai.azure.com/openai/v1",
]
CLASSIC_ENDPOINT = "https://res.openai.azure.com/"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Isolate every test from Azure settings present in the host environment."""
    for name in (
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY_TTS",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_ENDPOINT_TTS",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_API_VERSION_TTS",
        "OPENAI_API_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)


def make_model(endpoint=CLASSIC_ENDPOINT, **kwargs):
    model = AzureTextToSpeechModel(
        model_name="my-deployment",
        api_key="test-key",
        base_url=endpoint,
        **kwargs,
    )
    response = MagicMock()
    response.status_code = 200
    response.content = b"audio-bytes"
    model.client = MagicMock()
    model.client.post.return_value = response
    model.async_client = MagicMock()
    model.async_client.post = AsyncMock(return_value=response)
    return model


@pytest.mark.parametrize("endpoint", V1_ENDPOINTS)
class TestV1Mode:
    def test_init_without_api_version_does_not_raise(self, endpoint):
        model = make_model(endpoint)
        assert model.api_version is None

    def test_generate_speech_uses_versionless_url_and_model_field(self, endpoint):
        model = make_model(endpoint)
        response = model.generate_speech("hello")

        args, kwargs = model.client.post.call_args
        assert args[0] == f"{endpoint.rstrip('/')}/audio/speech"
        assert kwargs["json"]["model"] == "my-deployment"
        assert response.audio_data == b"audio-bytes"

    @pytest.mark.asyncio
    async def test_agenerate_speech_uses_versionless_url_and_model_field(
        self, endpoint
    ):
        model = make_model(endpoint)
        response = await model.agenerate_speech("hello")

        args, kwargs = model.async_client.post.call_args
        assert args[0] == f"{endpoint.rstrip('/')}/audio/speech"
        assert kwargs["json"]["model"] == "my-deployment"
        assert response.audio_data == b"audio-bytes"

    def test_api_version_kwarg_is_appended(self, endpoint):
        model = make_model(endpoint, api_version="2025-04-01-preview")
        model.generate_speech("hello")

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint.rstrip('/')}/audio/speech?api-version=2025-04-01-preview"
        )

    def test_api_version_from_env_is_appended(self, endpoint, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
        model = make_model(endpoint)
        model.generate_speech("hello")

        args, _ = model.client.post.call_args
        assert args[0].endswith("/audio/speech?api-version=2025-04-01-preview")


def test_v1_endpoint_from_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/openai/v1"
    )
    model = AzureTextToSpeechModel(model_name="my-deployment")
    assert model._build_url("audio/speech") == (
        "https://res.openai.azure.com/openai/v1/audio/speech"
    )


def test_v1_endpoint_from_modality_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", CLASSIC_ENDPOINT)
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT_TTS", "https://res.services.ai.azure.com/openai/v1/"
    )
    model = AzureTextToSpeechModel(model_name="my-deployment")
    assert model._build_url("audio/speech") == (
        "https://res.services.ai.azure.com/openai/v1/audio/speech"
    )


def test_v1_endpoint_from_config_azure_endpoint_is_detected():
    model = AzureTextToSpeechModel(
        model_name="my-deployment",
        api_key="test-key",
        azure_endpoint="https://res.openai.azure.com/openai/v1",
    )
    assert model._build_url("audio/speech") == (
        "https://res.openai.azure.com/openai/v1/audio/speech"
    )


class TestClassicModeUnchanged:
    def test_requires_api_version(self):
        with pytest.raises(ValueError, match="Azure OpenAI API version not found"):
            make_model()

    def test_missing_api_version_error_mentions_v1(self):
        with pytest.raises(ValueError, match="/openai/v1"):
            make_model()

    def test_generate_speech_uses_deployment_url(self):
        model = make_model(api_version="2024-10-21")
        model.generate_speech("hello")

        args, kwargs = model.client.post.call_args
        assert args[0] == (
            "https://res.openai.azure.com/openai/deployments/my-deployment/"
            "audio/speech?api-version=2024-10-21"
        )
        assert kwargs["json"]["model"] == "my-deployment"

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://res.openai.azure.com/openai/v1/proxy",
            "https://res.openai.azure.com/openai/v10",
            "https://res.openai.azure.com/v1",
        ],
    )
    def test_lookalike_endpoints_stay_classic(self, endpoint):
        model = make_model(endpoint, api_version="2024-10-21")
        model.generate_speech("hello")

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint}/openai/deployments/my-deployment/audio/speech"
            "?api-version=2024-10-21"
        )
