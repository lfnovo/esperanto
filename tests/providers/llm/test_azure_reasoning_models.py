"""Tests for Azure reasoning model support."""

import asyncio
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from esperanto.providers.llm.azure import AzureLanguageModel


@pytest.fixture
def azure_config():
    """Azure configuration for testing."""
    return {
        "api_key": "test-key",
        "config": {
            "azure_endpoint": "https://test.openai.azure.com/",
            "api_version": "2024-02-01",
        }
    }


class TestAzureReasoningModels:
    """Test Azure reasoning model support."""

    @pytest.mark.parametrize("model_name", ["o1-preview", "o1-mini", "o3-mini", "o4-mini", "gpt-5", "gpt-5-mini"])
    def test_is_reasoning_model_detection(self, azure_config, model_name):
        """Test reasoning model detection."""
        with patch('httpx.Client'), patch('httpx.AsyncClient'):
            model = AzureLanguageModel(model_name=model_name, **azure_config)
            assert model._is_reasoning_model() is True

    @pytest.mark.parametrize("model_name", ["gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"])
    def test_is_not_reasoning_model_detection(self, azure_config, model_name):
        """Test non-reasoning model detection."""
        with patch('httpx.Client'), patch('httpx.AsyncClient'):
            model = AzureLanguageModel(model_name=model_name, **azure_config)
            assert model._is_reasoning_model() is False

    def test_reasoning_model_api_kwargs(self, azure_config):
        """Test API kwargs for reasoning models."""
        with patch('httpx.Client'), patch('httpx.AsyncClient'):
            model = AzureLanguageModel(
                model_name="o1-preview",
                max_tokens=1000,
                temperature=0.7,
                top_p=0.9,
                **azure_config
            )

            api_kwargs = model._get_api_kwargs()

            # For reasoning models, should use max_completion_tokens
            assert "max_completion_tokens" in api_kwargs
            assert api_kwargs["max_completion_tokens"] == 1000
            assert "max_tokens" not in api_kwargs

            # Should not include temperature or top_p for reasoning models
            assert "temperature" not in api_kwargs
            assert "top_p" not in api_kwargs

            # Other params should still be present
            assert api_kwargs["model"] == "o1-preview"
            assert "stream" in api_kwargs

    def test_reasoning_model_api_kwargs_default_max_tokens(self, azure_config):
        """Test API kwargs for reasoning models with default max_tokens."""
        with patch('httpx.Client'), patch('httpx.AsyncClient'):

            model = AzureLanguageModel(
                model_name="o1-preview",
                max_tokens=850,  # Default value
                **azure_config
            )

            api_kwargs = model._get_api_kwargs()

            # Should skip max_completion_tokens when using default value
            assert "max_completion_tokens" not in api_kwargs
            assert "max_tokens" not in api_kwargs

    def test_non_reasoning_model_api_kwargs(self, azure_config):
        """Test API kwargs for non-reasoning models."""
        with patch('httpx.Client'), patch('httpx.AsyncClient'):

            model = AzureLanguageModel(
                model_name="gpt-4",
                max_tokens=1000,
                temperature=0.7,
                top_p=0.9,
                **azure_config
            )

            api_kwargs = model._get_api_kwargs()

            # For non-reasoning models, should use max_tokens
            assert "max_tokens" in api_kwargs
            assert api_kwargs["max_tokens"] == 1000
            assert "max_completion_tokens" not in api_kwargs

            # Should include temperature and top_p for non-reasoning models
            assert api_kwargs["temperature"] == 0.7
            assert api_kwargs["top_p"] == 0.9

    def test_reasoning_model_to_langchain(self, azure_config):
        """Test LangChain conversion for reasoning models."""
        with patch('httpx.Client'), \
             patch('httpx.AsyncClient'), \
             patch('langchain_openai.AzureChatOpenAI') as mock_azure_chat, \
             patch.object(AzureLanguageModel, '_clean_config', side_effect=lambda x: x):

            model = AzureLanguageModel(
                model_name="o1-preview",
                max_tokens=1000,
                temperature=0.7,
                top_p=0.9,
                **azure_config
            )

            model.to_langchain()

            # Verify the call was made with correct kwargs
            call_kwargs = mock_azure_chat.call_args[1]

            # LangChain expects max_completion_tokens as a first-class argument.
            assert call_kwargs["max_completion_tokens"] == 1000
            assert "max_completion_tokens" not in call_kwargs.get("model_kwargs", {})
            assert "max_tokens" not in call_kwargs

            # Should set specific values for reasoning models
            assert call_kwargs["temperature"] == 1
            # top_p should not be present (filtered out since it's None)
            assert "top_p" not in call_kwargs

    def test_reasoning_model_to_langchain_default_max_tokens(self, azure_config):
        """Test LangChain conversion for reasoning models with default max_tokens."""
        with patch('httpx.Client'), \
             patch('httpx.AsyncClient'), \
             patch('langchain_openai.AzureChatOpenAI') as mock_azure_chat, \
             patch.object(AzureLanguageModel, '_clean_config', side_effect=lambda x: x):

            model = AzureLanguageModel(
                model_name="o1-preview",
                max_tokens=850,  # Default value
                temperature=0.7,
                top_p=0.9,
                **azure_config
            )

            model.to_langchain()

            # Verify the call was made with correct kwargs
            call_kwargs = mock_azure_chat.call_args[1]

            # Should not include max_completion_tokens when using default value
            assert "max_completion_tokens" not in call_kwargs
            assert "max_completion_tokens" not in call_kwargs.get("model_kwargs", {})
            assert "max_tokens" not in call_kwargs

            # Should set specific values for reasoning models
            assert call_kwargs["temperature"] == 1
            # top_p should not be present (filtered out since it's None)
            assert "top_p" not in call_kwargs

    def test_non_reasoning_model_to_langchain(self, azure_config):
        """Test LangChain conversion for non-reasoning models."""
        with patch('httpx.Client'), \
             patch('httpx.AsyncClient'), \
             patch('langchain_openai.AzureChatOpenAI') as mock_azure_chat, \
             patch.object(AzureLanguageModel, '_clean_config', side_effect=lambda x: x):

            model = AzureLanguageModel(
                model_name="gpt-4",
                max_tokens=1000,
                temperature=0.7,
                top_p=0.9,
                **azure_config
            )

            model.to_langchain()

            # Verify the call was made with correct kwargs
            call_kwargs = mock_azure_chat.call_args[1]

            # Should use max_tokens for non-reasoning models
            assert "max_tokens" in call_kwargs
            assert call_kwargs["max_tokens"] == 1000
            assert "max_completion_tokens" not in call_kwargs

            # Should preserve original values for non-reasoning models
            assert call_kwargs["temperature"] == 0.7
            assert call_kwargs["top_p"] == 0.9


class TestPerCallMaxTokens850:
    """Per-call max_tokens=850 must be honored on Azure reasoning models too
    (cubic regression catch on PR #164)."""

    def test_reasoning_model_per_call_max_tokens_850_honored(self, azure_config):
        """o1 + per-call max_tokens=850 → max_completion_tokens=850 reaches the API."""
        from unittest.mock import patch
        with patch('httpx.Client'), patch('httpx.AsyncClient'):
            model = AzureLanguageModel(
                model_name="o1-preview",
                max_tokens=850,  # also the instance default
                **azure_config
            )
            kwargs = model._get_api_kwargs(max_tokens=850)
            assert kwargs.get("max_completion_tokens") == 850, (
                "Per-call max_tokens=850 must reach the API on reasoning models"
            )

    def test_reasoning_model_default_max_tokens_still_skipped(self, azure_config):
        """o1 + no per-call override + instance default 850 → max_completion_tokens not sent."""
        from unittest.mock import patch
        with patch('httpx.Client'), patch('httpx.AsyncClient'):
            model = AzureLanguageModel(
                model_name="o1-preview",
                max_tokens=850,
                **azure_config
            )
            kwargs = model._get_api_kwargs()
            assert "max_completion_tokens" not in kwargs
            assert "max_tokens" not in kwargs


# The model sets sampling values, which Esperanto reports dropping (#489).
@pytest.mark.filterwarnings("ignore:Model .* is handled as a reasoning model")
@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize(
    "deployment, instance, overrides, limit",
    [
        ("o1", 850, {}, None),
        ("o3-mini", 512, {}, 512),
        ("o3-mini", 512, {"max_tokens": 300}, 300),
        ("o4-mini", 512, {"max_tokens": 850}, 850),
        ("o4-mini", 512, {"max_completion_tokens": 400}, 400),
        ("gpt-5", 512, {"max_tokens": 300, "max_completion_tokens": 400}, 400),
    ],
)
def test_langchain_legacy_reasoning_request_payload(
    azure_config, deployment, instance, overrides, limit
):
    model = AzureLanguageModel(
        model_name=deployment, max_tokens=instance, temperature=0.4, top_p=0.8, **azure_config
    )
    try:
        chat = model.to_langchain(**overrides)
    finally:
        model.close()
        asyncio.run(model.aclose())
    try:
        payload = chat._get_request_payload([HumanMessage(content="Offline check")])
    finally:
        chat.http_client.close()
        asyncio.run(chat.http_async_client.aclose())

    assert payload["temperature"] == 1
    assert "top_p" not in payload
    assert "max_tokens" not in payload
    if limit is None:
        assert "max_completion_tokens" not in payload
    else:
        assert payload["max_completion_tokens"] == limit
