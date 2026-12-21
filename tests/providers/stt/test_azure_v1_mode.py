"""Tests for Azure OpenAI v1 GA API mode in the speech-to-text provider.

v1 mode is inferred when the endpoint ends in ``/openai/v1``. The URL is then
versionless, the deployment travels in the ``model`` form field, and
``api_version`` is optional. Any other endpoint keeps the classic deployment URL
and still requires ``api_version``.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from esperanto.providers.stt.azure import AzureSpeechToTextModel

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
        "AZURE_OPENAI_API_KEY_STT",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_ENDPOINT_STT",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_API_VERSION_STT",
        "OPENAI_API_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def audio_file(tmp_path):
    path = tmp_path / "test.mp3"
    path.write_bytes(b"mock audio content")
    return str(path)


def make_model(endpoint=CLASSIC_ENDPOINT, **config):
    model = AzureSpeechToTextModel(
        model_name="my-deployment",
        config={"api_key": "test-key", "azure_endpoint": endpoint, **config},
    )
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {"text": "hello"}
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

    def test_transcribe_uses_versionless_url_and_model_field(
        self, endpoint, audio_file
    ):
        model = make_model(endpoint)
        assert model.transcribe(audio_file).text == "hello"

        args, kwargs = model.client.post.call_args
        assert args[0] == f"{endpoint.rstrip('/')}/audio/transcriptions"
        assert kwargs["data"]["model"] == "my-deployment"

    @pytest.mark.asyncio
    async def test_atranscribe_uses_versionless_url_and_model_field(
        self, endpoint, audio_file
    ):
        model = make_model(endpoint)
        assert (await model.atranscribe(audio_file)).text == "hello"

        args, kwargs = model.async_client.post.call_args
        assert args[0] == f"{endpoint.rstrip('/')}/audio/transcriptions"
        assert kwargs["data"]["model"] == "my-deployment"

    def test_api_version_from_config_is_appended(self, endpoint, audio_file):
        model = make_model(endpoint, api_version="2025-04-01-preview")
        model.transcribe(audio_file)

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint.rstrip('/')}/audio/transcriptions"
            "?api-version=2025-04-01-preview"
        )

    def test_api_version_from_env_is_appended(
        self, endpoint, audio_file, monkeypatch
    ):
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
        model = make_model(endpoint)
        model.transcribe(audio_file)

        args, _ = model.client.post.call_args
        assert args[0].endswith("/audio/transcriptions?api-version=2025-04-01-preview")


def test_v1_endpoint_from_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/openai/v1"
    )
    model = AzureSpeechToTextModel(model_name="my-deployment")
    assert model._build_url("audio/transcriptions") == (
        "https://res.openai.azure.com/openai/v1/audio/transcriptions"
    )


def test_v1_endpoint_from_modality_env_is_detected(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", CLASSIC_ENDPOINT)
    monkeypatch.setenv(
        "AZURE_OPENAI_ENDPOINT_STT", "https://res.services.ai.azure.com/openai/v1/"
    )
    model = AzureSpeechToTextModel(model_name="my-deployment")
    assert model._build_url("audio/transcriptions") == (
        "https://res.services.ai.azure.com/openai/v1/audio/transcriptions"
    )


class TestClassicModeUnchanged:
    def test_requires_api_version(self):
        with pytest.raises(ValueError, match="Azure OpenAI API version not found"):
            make_model()

    def test_missing_api_version_error_mentions_v1(self):
        with pytest.raises(ValueError, match="/openai/v1"):
            make_model()

    def test_transcribe_uses_deployment_url(self, audio_file):
        model = make_model(api_version="2024-10-21")
        model.transcribe(audio_file)

        args, kwargs = model.client.post.call_args
        assert args[0] == (
            "https://res.openai.azure.com/openai/deployments/my-deployment/"
            "audio/transcriptions?api-version=2024-10-21"
        )
        assert kwargs["data"]["model"] == "my-deployment"

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://res.openai.azure.com/openai/v1/proxy",
            "https://res.openai.azure.com/openai/v10",
            "https://res.openai.azure.com/v1",
        ],
    )
    def test_lookalike_endpoints_stay_classic(self, endpoint, audio_file):
        model = make_model(endpoint, api_version="2024-10-21")
        model.transcribe(audio_file)

        args, _ = model.client.post.call_args
        assert args[0] == (
            f"{endpoint}/openai/deployments/my-deployment/audio/transcriptions"
            "?api-version=2024-10-21"
        )
