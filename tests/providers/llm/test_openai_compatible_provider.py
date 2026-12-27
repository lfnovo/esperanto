"""Tests for OpenAI-compatible language model provider."""

import json
import os
from copy import deepcopy
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from esperanto.providers.llm.openai_compatible import OpenAICompatibleLanguageModel

from .fake_stream import openai_events, serve, texts_of


class TestOpenAICompatibleLanguageModel:
    """Test suite for OpenAI-compatible language model."""

    def test_provider_name(self):
        """Test that provider name is correctly returned."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        assert model.provider == "openai-compatible"

    def test_initialization_with_direct_params(self):
        """Test initialization with direct parameters."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        assert model.api_key == "test-key"
        assert model.base_url == "http://localhost:1234"

    def test_initialization_with_env_vars(self):
        """Test initialization with environment variables."""
        with patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_API_KEY": "env-test-key",
            "OPENAI_COMPATIBLE_BASE_URL": "http://env-localhost:8080"
        }):
            model = OpenAICompatibleLanguageModel()
            assert model.api_key == "env-test-key"
            assert model.base_url == "http://env-localhost:8080"

    def test_initialization_with_config(self):
        """Test initialization with config dictionary."""
        config = {
            "api_key": "config-key",
            "base_url": "http://config-localhost:9090"
        }
        model = OpenAICompatibleLanguageModel(config=config)
        assert model.api_key == "config-key"
        assert model.base_url == "http://config-localhost:9090"

    def test_configuration_precedence(self):
        """Test that configuration precedence works correctly."""
        # Factory config should override environment variables
        with patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_API_KEY": "env-key",
            "OPENAI_COMPATIBLE_BASE_URL": "http://env-localhost:8080"
        }):
            config = {
                "api_key": "config-key",
                "base_url": "http://config-localhost:9090"
            }
            model = OpenAICompatibleLanguageModel(config=config)
            assert model.api_key == "config-key"
            assert model.base_url == "http://config-localhost:9090"

    def test_initialization_without_base_url(self):
        """Test that initialization fails without base URL."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="OpenAI-compatible base URL is required"):
                OpenAICompatibleLanguageModel(api_key="test-key")

    def test_initialization_without_api_key(self):
        """Test that initialization succeeds without API key using default value."""
        with patch.dict(os.environ, {}, clear=True):
            model = OpenAICompatibleLanguageModel(base_url="http://localhost:1234")
            assert model.api_key == "not-required"

    def test_initialization_without_both_required_params(self):
        """Test that initialization fails without base URL (only base URL is required)."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="OpenAI-compatible base URL is required"):
                OpenAICompatibleLanguageModel()

    def test_base_url_trailing_slash_removal(self):
        """Test that trailing slashes are removed from base URL."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234/"
        )
        assert model.base_url == "http://localhost:1234"

    def test_base_url_multiple_trailing_slashes(self):
        """Test that multiple trailing slashes are removed."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234///"
        )
        assert model.base_url == "http://localhost:1234"

    def test_get_default_model(self):
        """Test that default model is returned correctly."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        assert model._get_default_model() == "gpt-3.5-turbo"

    def test_get_api_kwargs(self):
        """Test that API kwargs are returned correctly."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234",
            temperature=0.7,
            max_tokens=1000
        )
        kwargs = model._get_api_kwargs()
        assert "temperature" in kwargs
        assert "max_tokens" in kwargs
        assert kwargs["temperature"] == 0.7
        assert kwargs["max_tokens"] == 1000

    def test_get_api_kwargs_has_no_stream(self):
        """The payload sets stream, never _get_api_kwargs."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234",
            streaming=True
        )
        kwargs = model._get_api_kwargs()
        assert "streaming" not in kwargs
        assert "stream" not in kwargs

    def test_models_property_success(self):
        """Test successful models property call."""
        # Mock the HTTP response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {
                    "id": "test-model-1",
                    "owned_by": "test-provider",
                    "context_window": 4096
                },
                {
                    "id": "test-model-2",
                    "owned_by": "test-provider"
                }
            ]
        }
        
        mock_client_instance = Mock()
        mock_client_instance.get.return_value = mock_response
        
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        model.client = mock_client_instance
        
        models = model.models
        assert len(models) == 2
        assert models[0].id == "test-model-1"
        assert models[0].owned_by == "test-provider"
        assert models[0].context_window == 4096
        assert models[1].id == "test-model-2"
        assert models[1].owned_by == "test-provider"

    def test_models_property_failure(self):
        """Test models property graceful failure."""
        # Mock the HTTP response to raise an exception
        mock_client_instance = Mock()
        mock_client_instance.get.side_effect = Exception("Network error")
        
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        model.client = mock_client_instance
        
        # Should return empty list on failure
        models = model.models
        assert models == []

    def test_handle_error_openai_format(self):
        """Test error handling with OpenAI-format error response."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        
        # Mock response with OpenAI-format error
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = {
            "error": {
                "message": "Invalid request format",
                "type": "invalid_request_error"
            }
        }
        
        with pytest.raises(RuntimeError, match="OpenAI-compatible endpoint error: Invalid request format"):
            model._handle_error(mock_response)

    def test_handle_error_http_only(self):
        """Test error handling with HTTP-only error response."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        
        # Mock response with non-JSON error
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_response.json.side_effect = Exception("Not JSON")
        
        with pytest.raises(RuntimeError, match="OpenAI-compatible endpoint error: HTTP 500: Internal Server Error"):
            model._handle_error(mock_response)

    def test_handle_error_success_response(self):
        """Test that successful responses don't raise errors."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )
        
        # Mock successful response
        mock_response = Mock()
        mock_response.status_code = 200
        
        # Should not raise any exception
        model._handle_error(mock_response)

    def test_langchain_integration(self):
        """Test LangChain integration."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234",
            model_name="test-model",
            temperature=0.5,
            max_tokens=500
        )
        
        # Mock the langchain import inside the method
        with patch('langchain_openai.ChatOpenAI') as mock_chat_openai:
            mock_instance = Mock()
            mock_chat_openai.return_value = mock_instance
            
            result = model.to_langchain()
            
            # Verify ChatOpenAI was called with correct parameters
            mock_chat_openai.assert_called_once()
            call_args = mock_chat_openai.call_args[1]
            assert call_args["api_key"] == "test-key"
            assert call_args["base_url"] == "http://localhost:1234"
            assert call_args["model"] == "test-model"
            assert call_args["temperature"] == 0.5
            assert call_args["max_tokens"] == 500
            assert result == mock_instance

    def test_langchain_integration_with_structured_output(self):
        """Test LangChain integration with structured output (non-LM Studio port)."""
        # Use port 8080 (not 1234) to test that response_format IS set
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080",
            structured={"type": "json"}
        )

        with patch('langchain_openai.ChatOpenAI') as mock_chat_openai:
            model.to_langchain()

            call_args = mock_chat_openai.call_args[1]
            assert "model_kwargs" in call_args
            assert call_args["model_kwargs"]["response_format"] == {"type": "json_object"}

    def test_langchain_integration_lmstudio_skips_response_format(self):
        """Test LangChain integration skips response_format for LM Studio (port 1234)."""
        # Port 1234 is the default LM Studio port - response_format should be skipped
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234",
            structured={"type": "json"}
        )

        with patch('langchain_openai.ChatOpenAI') as mock_chat_openai:
            model.to_langchain()

            call_args = mock_chat_openai.call_args[1]
            assert "model_kwargs" in call_args
            # response_format should NOT be set for LM Studio
            assert "response_format" not in call_args["model_kwargs"]

    def test_langchain_integration_reasoning_model(self):
        """Test LangChain integration with reasoning model (o1)."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234",
            model_name="o1-preview",
            max_tokens=1000,
            temperature=0.7
        )
        
        with patch('langchain_openai.ChatOpenAI') as mock_chat_openai:
            model.to_langchain()
            
            call_args = mock_chat_openai.call_args[1]
            # For reasoning models, max_tokens becomes max_completion_tokens
            assert "max_completion_tokens" in call_args
            assert "max_tokens" not in call_args
            assert call_args["max_completion_tokens"] == 1000
            # Temperature should be set to 1 for reasoning models
            assert call_args["temperature"] == 1
            # top_p should be None for reasoning models
            assert call_args.get("top_p") is None

    def test_langchain_integration_import_error(self):
        """Test LangChain integration with missing import."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234"
        )

        with patch('builtins.__import__', side_effect=ImportError("No module named 'langchain_openai'")):
            with pytest.raises(ImportError, match="Langchain integration requires langchain_openai"):
                model.to_langchain()

    def test_provider_specific_env_var_precedence(self):
        """Test that provider-specific env vars take precedence over generic ones."""
        with patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_BASE_URL_LLM": "http://llm-specific:1234",
            "OPENAI_COMPATIBLE_BASE_URL": "http://generic:5678",
            "OPENAI_COMPATIBLE_API_KEY_LLM": "llm-specific-key",
            "OPENAI_COMPATIBLE_API_KEY": "generic-key"
        }):
            model = OpenAICompatibleLanguageModel()
            assert model.base_url == "http://llm-specific:1234"
            assert model.api_key == "llm-specific-key"

    def test_fallback_to_generic_env_var(self):
        """Test fallback to generic env vars when provider-specific ones are not set."""
        with patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_BASE_URL": "http://generic:5678",
            "OPENAI_COMPATIBLE_API_KEY": "generic-key"
        }, clear=True):
            model = OpenAICompatibleLanguageModel()
            assert model.base_url == "http://generic:5678"
            assert model.api_key == "generic-key"

    def test_config_overrides_provider_specific_env_vars(self):
        """Test that config parameters override provider-specific env vars."""
        with patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_BASE_URL_LLM": "http://llm-env:1234",
            "OPENAI_COMPATIBLE_API_KEY_LLM": "llm-env-key"
        }):
            config = {
                "base_url": "http://config:9090",
                "api_key": "config-key"
            }
            model = OpenAICompatibleLanguageModel(config=config)
            assert model.base_url == "http://config:9090"
            assert model.api_key == "config-key"

    def test_direct_params_override_all_env_vars(self):
        """Test that direct parameters override all environment variables."""
        with patch.dict(os.environ, {
            "OPENAI_COMPATIBLE_BASE_URL_LLM": "http://llm-env:1234",
            "OPENAI_COMPATIBLE_BASE_URL": "http://generic-env:5678",
            "OPENAI_COMPATIBLE_API_KEY_LLM": "llm-env-key",
            "OPENAI_COMPATIBLE_API_KEY": "generic-env-key"
        }):
            model = OpenAICompatibleLanguageModel(
                base_url="http://direct:3000",
                api_key="direct-key"
            )
            assert model.base_url == "http://direct:3000"
            assert model.api_key == "direct-key"

    def test_error_message_mentions_both_env_vars(self):
        """Test that error message mentions both provider-specific and generic env vars."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError) as exc_info:
                OpenAICompatibleLanguageModel(api_key="test-key")
            error_message = str(exc_info.value)
            assert "OPENAI_COMPATIBLE_BASE_URL_LLM" in error_message
            assert "OPENAI_COMPATIBLE_BASE_URL" in error_message

    def test_is_likely_lmstudio_port_1234(self):
        """Test that port 1234 is detected as likely LM Studio."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234/v1"
        )
        assert model._is_likely_lmstudio() is True

    def test_is_likely_lmstudio_other_port(self):
        """Test that other ports are not detected as LM Studio."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1"
        )
        assert model._is_likely_lmstudio() is False

    def test_is_likely_lmstudio_port_12345_not_matched(self):
        """Test that port 12345 is NOT detected as LM Studio (regression test)."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:12345/v1"
        )
        assert model._is_likely_lmstudio() is False

    def test_is_likely_lmstudio_port_12346_not_matched(self):
        """Test that port 12346 is NOT detected as LM Studio (regression test)."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:12346/v1"
        )
        assert model._is_likely_lmstudio() is False

    def test_is_likely_lmstudio_127_0_0_1(self):
        """Test that 127.0.0.1:1234 is detected as likely LM Studio."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://127.0.0.1:1234/v1"
        )
        assert model._is_likely_lmstudio() is True

    def test_response_format_skipped_for_lmstudio(self):
        """Test that response_format is skipped for LM Studio (port 1234)."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234/v1",
            structured={"type": "json_object"}
        )
        kwargs = model._get_api_kwargs()
        assert "response_format" not in kwargs

    def test_response_format_included_for_other_ports(self):
        """Test that response_format is included for non-LM Studio endpoints."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1",
            structured={"type": "json_object"}
        )
        kwargs = model._get_api_kwargs()
        assert "response_format" in kwargs
        assert kwargs["response_format"] == {"type": "json_object"}

    def test_response_format_included_for_lmstudio_in_json_schema_mode(self):
        """Schema mode should not be skipped for LM Studio so it can fail fast."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:1234/v1",
            structured={
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"capital": {"type": "string"}},
                    "required": ["capital"],
                },
            },
        )
        kwargs = model._get_api_kwargs()
        assert "response_format" in kwargs
        assert kwargs["response_format"]["type"] == "json_schema"

    def test_response_format_unsupported_flag_does_not_skip_json_schema(self):
        """Schema mode should not silently downgrade even after unsupported flag."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1",
            structured={
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"capital": {"type": "string"}},
                },
            },
        )
        model._response_format_unsupported = True
        kwargs = model._get_api_kwargs()
        assert "response_format" in kwargs
        assert kwargs["response_format"]["type"] == "json_schema"

    def test_is_response_format_error(self):
        """Test detection of response_format error message."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1"
        )
        # Test the specific error from LM Studio
        error = RuntimeError("'response_format.type' must be 'json_schema' or 'text'")
        assert model._is_response_format_error(error) is True

        # Test other errors
        other_error = RuntimeError("Some other error")
        assert model._is_response_format_error(other_error) is False

    def test_response_format_unsupported_flag(self):
        """Test that _response_format_unsupported flag is properly set."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1",
            structured={"type": "json_object"}
        )
        # Initially should be False
        assert model._response_format_unsupported is False

        # After setting the flag, response_format should be skipped
        model._response_format_unsupported = True
        kwargs = model._get_api_kwargs()
        assert "response_format" not in kwargs

    def test_chat_complete_json_schema_fails_fast_no_retry(self):
        """Schema mode should not retry without response_format."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1",
            structured={
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"capital": {"type": "string"}},
                    "required": ["capital"],
                },
            },
        )
        with patch.object(
            OpenAICompatibleLanguageModel,
            "_make_chat_request",
            side_effect=RuntimeError("response_format type 'json_schema' is not supported"),
        ) as mock_super_chat:
            with pytest.raises(
                RuntimeError,
                match="does not support schema-driven structured output",
            ):
                model.chat_complete([{"role": "user", "content": "Capital?"}])

        assert mock_super_chat.call_count == 1
        assert model._response_format_unsupported is False

    @pytest.mark.asyncio
    async def test_achat_complete_json_schema_fails_fast_no_retry(self):
        """Async schema mode should not retry without response_format."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1",
            structured={
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"capital": {"type": "string"}},
                    "required": ["capital"],
                },
            },
        )
        with patch.object(
            OpenAICompatibleLanguageModel,
            "_amake_chat_request",
            side_effect=RuntimeError("response_format type 'json_schema' is not supported"),
        ) as mock_super_achat:
            with pytest.raises(
                RuntimeError,
                match="does not support schema-driven structured output",
            ):
                await model.achat_complete([{"role": "user", "content": "Capital?"}])

        assert mock_super_achat.call_count == 1
        assert model._response_format_unsupported is False

    def test_chat_complete_json_schema_preserves_non_support_errors(self):
        """Schema mode should not misclassify unrelated errors as unsupported."""
        model = OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080/v1",
            structured={
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"capital": {"type": "string"}},
                },
            },
        )
        with patch.object(
            OpenAICompatibleLanguageModel,
            "_make_chat_request",
            side_effect=RuntimeError("HTTP 500: Internal Server Error"),
        ) as mock_super_chat:
            with pytest.raises(RuntimeError, match="HTTP 500: Internal Server Error"):
                model.chat_complete([{"role": "user", "content": "Capital?"}])

        assert mock_super_chat.call_count == 1
        assert model._response_format_unsupported is False


def _make_mock_response(content="Hello!"):
    """Build a minimal mock chat completion HTTP response."""
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "chatcmpl-test",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "created": 1234567890,
        "model": "test-model",
        "usage": {"completion_tokens": 5, "prompt_tokens": 10, "total_tokens": 15},
    }
    return mock_response


class TestExtraBody:
    """Tests for extra_body passthrough in chat_complete / achat_complete."""

    MESSAGES = [{"role": "user", "content": "hi"}]
    RESERVED = {
        "stream": True,
        "tools": [],
        "tool_choice": "none",
        "parallel_tool_calls": False,
    }

    @pytest.fixture
    def mocked_model(self):
        def make_model(config):
            model = self._model(config=config)
            model.client = Mock()
            model.client.post.return_value = _make_mock_response()
            model.async_client = AsyncMock()
            model.async_client.post.return_value = _make_mock_response()
            return model

        with patch("langchain_openai.ChatOpenAI") as chat_openai:
            yield make_model, chat_openai

    @pytest.mark.parametrize("config", [
        {}, {"extra_body": None}, {"extra_body": {}}, {"extra_body": RESERVED},
    ])
    def test_langchain_omits_empty_extra_body(self, mocked_model, config):
        make_model, chat_openai = mocked_model
        make_model(config).to_langchain()
        assert "extra_body" not in chat_openai.call_args.kwargs

    LANGCHAIN_EXTRAS = {
        "top_k": 40,
        "guided_json": {"value": None, "enabled": False, "limit": 0, "stream": True},
    }

    def test_langchain_passes_filtered_extra_body(self, mocked_model):
        """Reserved top-level keys are stripped; nested falsy values survive."""
        make_model, chat_openai = mocked_model
        config = {"extra_body": {**self.RESERVED, **deepcopy(self.LANGCHAIN_EXTRAS)}}
        make_model(config).to_langchain()
        assert chat_openai.call_args.kwargs["extra_body"] == self.LANGCHAIN_EXTRAS

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client", ["client", "async_client"])
    async def test_langchain_extra_body_matches_native(self, mocked_model, client):
        """The LangChain extra_body equals what the native call adds to its payload."""
        make_model, chat_openai = mocked_model
        config = {"extra_body": {**self.RESERVED, **deepcopy(self.LANGCHAIN_EXTRAS)}}
        model = make_model(config)
        control = make_model({})
        kwargs = {
            "stream": False,
            "tools": [self._tool()],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        }
        for instance in (control, model):
            if client == "client":
                instance.chat_complete(self.MESSAGES, **kwargs)
            else:
                await instance.achat_complete(self.MESSAGES, **kwargs)

        model.to_langchain()
        extras = chat_openai.call_args.kwargs["extra_body"]
        baseline = getattr(control, client).post.call_args.kwargs["json"]
        payload = getattr(model, client).post.call_args.kwargs["json"]
        assert payload == {**baseline, **extras}

    def test_langchain_extra_body_does_not_alias_config(self, mocked_model):
        """Mutating the extra_body handed to LangChain leaves the caller config intact."""
        make_model, chat_openai = mocked_model
        config = {"extra_body": deepcopy(self.LANGCHAIN_EXTRAS)}
        snapshot = deepcopy(config)
        make_model(config).to_langchain()

        chat_openai.call_args.kwargs["extra_body"]["guided_json"]["limit"] = 99
        assert config == snapshot

    def _model(self, **kwargs):
        return OpenAICompatibleLanguageModel(
            api_key="test-key",
            base_url="http://localhost:8080",
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    # Sync                                                                 #
    # ------------------------------------------------------------------ #

    def test_instance_extra_body_sent_in_payload(self):
        """Instance-level extra_body keys appear in the outgoing JSON payload."""
        model = self._model(config={"extra_body": {"top_k": 40}})
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        model.chat_complete(self.MESSAGES)

        payload = model.client.post.call_args[1]["json"]
        assert payload["top_k"] == 40
        assert payload["model"] is not None
        assert payload["messages"] == self.MESSAGES

    def test_per_call_extra_body_sent_in_payload(self):
        """Per-call extra_body keys appear in the outgoing JSON payload."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        model.chat_complete(self.MESSAGES, extra_body={"guided_json": {}})

        payload = model.client.post.call_args[1]["json"]
        assert payload["guided_json"] == {}

    def test_merge_semantics_per_call_wins(self):
        """Per-call extra_body wins on key collision with instance-level extras."""
        model = self._model(config={"extra_body": {"top_k": 40}})
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        model.chat_complete(self.MESSAGES, extra_body={"top_k": 99, "guided_json": {}})

        payload = model.client.post.call_args[1]["json"]
        assert payload["top_k"] == 99
        assert payload["guided_json"] == {}

    def test_none_per_call_uses_only_instance_extras(self):
        """Passing extra_body=None leaves only instance-level extras in payload."""
        model = self._model(config={"extra_body": {"top_k": 40}})
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        model.chat_complete(self.MESSAGES, extra_body=None)

        payload = model.client.post.call_args[1]["json"]
        assert payload["top_k"] == 40

    def test_empty_per_call_uses_only_instance_extras(self):
        """Passing extra_body={} leaves only instance-level extras in payload."""
        model = self._model(config={"extra_body": {"top_k": 40}})
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        model.chat_complete(self.MESSAGES, extra_body={})

        payload = model.client.post.call_args[1]["json"]
        assert payload["top_k"] == 40

    def test_no_extra_body_at_all(self):
        """With no instance or per-call extra_body, payload contains only standard keys."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        model.chat_complete(self.MESSAGES)

        payload = model.client.post.call_args[1]["json"]
        assert "top_k" not in payload
        assert "guided_json" not in payload

    def test_streaming_inherits_merged_extras(self):
        """Streaming chat_complete includes merged extra_body in the outgoing payload."""
        model = self._model(config={"extra_body": {"top_k": 40}})

        server = serve(model, openai_events(["hi"]))

        chunks = list(model.chat_complete(self.MESSAGES, stream=True, extra_body={"guided_json": {}}))

        assert texts_of(chunks) == ["hi"]
        assert server.payload["stream"] is True
        assert server.payload["top_k"] == 40
        assert server.payload["guided_json"] == {}

    # ------------------------------------------------------------------ #
    # Async                                                                #
    # ------------------------------------------------------------------ #

    @pytest.mark.asyncio
    async def test_async_instance_extra_body_sent_in_payload(self):
        """Async: instance-level extra_body keys appear in the outgoing JSON payload."""
        model = self._model(config={"extra_body": {"top_k": 40}})
        mock_resp = _make_mock_response()
        model.async_client = AsyncMock()
        model.async_client.post.return_value = mock_resp

        await model.achat_complete(self.MESSAGES)

        payload = model.async_client.post.call_args[1]["json"]
        assert payload["top_k"] == 40

    @pytest.mark.asyncio
    async def test_async_per_call_extra_body_sent_in_payload(self):
        """Async: per-call extra_body keys appear in the outgoing JSON payload."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.async_client = AsyncMock()
        model.async_client.post.return_value = mock_resp

        await model.achat_complete(self.MESSAGES, extra_body={"guided_json": {}})

        payload = model.async_client.post.call_args[1]["json"]
        assert payload["guided_json"] == {}

    @pytest.mark.asyncio
    async def test_async_merge_semantics_per_call_wins(self):
        """Async: per-call extra_body wins on key collision with instance-level extras."""
        model = self._model(config={"extra_body": {"top_k": 40}})
        mock_resp = _make_mock_response()
        model.async_client = AsyncMock()
        model.async_client.post.return_value = mock_resp

        await model.achat_complete(self.MESSAGES, extra_body={"top_k": 99, "guided_json": {}})

        payload = model.async_client.post.call_args[1]["json"]
        assert payload["top_k"] == 99
        assert payload["guided_json"] == {}

    @pytest.mark.asyncio
    async def test_async_streaming_inherits_merged_extras(self):
        """Async streaming: merged extra_body appears in the outgoing payload."""
        model = self._model(config={"extra_body": {"top_k": 40}})

        server = serve(model, openai_events(["hi"]))

        gen = await model.achat_complete(self.MESSAGES, stream=True, extra_body={"guided_json": {}})
        chunks = [chunk async for chunk in gen]

        assert texts_of(chunks) == ["hi"]
        assert server.payload["top_k"] == 40
        assert server.payload["guided_json"] == {}

    def test_extra_body_cannot_override_stream(self):
        """`stream` is reserved — extra_body cannot flip request mode from the response-parsing branch."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        # Caller asked for non-streaming, but tries to flip via extra_body.
        model.chat_complete(self.MESSAGES, stream=False, extra_body={"stream": True, "top_k": 40})

        payload = model.client.post.call_args[1]["json"]
        assert payload["stream"] is False  # request mode preserved
        assert payload["top_k"] == 40  # benign extras still pass through

    @pytest.mark.asyncio
    async def test_extra_body_cannot_override_stream_async(self):
        """Async counterpart: `stream` is reserved on async path too."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.async_client = AsyncMock()
        model.async_client.post.return_value = mock_resp

        await model.achat_complete(
            self.MESSAGES, stream=False, extra_body={"stream": True, "top_k": 40}
        )

        payload = model.async_client.post.call_args[1]["json"]
        assert payload["stream"] is False
        assert payload["top_k"] == 40

    # ------------------------------------------------------------------ #
    # Reserved tool-related keys                                          #
    # ------------------------------------------------------------------ #

    def _tool(self, name="get_weather"):
        """Build a minimal Tool for tests."""
        from esperanto.common_types import Tool, ToolFunction

        return Tool(
            type="function",
            function=ToolFunction(
                name=name,
                description="A test tool",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            ),
        )

    def test_extra_body_cannot_override_tools(self):
        """`tools` is reserved — extra_body cannot replace the resolved tool set."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        resolved_tool = self._tool("get_weather")
        rogue_tools = [{"type": "function", "function": {"name": "rogue"}}]

        model.chat_complete(
            self.MESSAGES,
            tools=[resolved_tool],
            extra_body={"tools": rogue_tools, "top_k": 40},
        )

        payload = model.client.post.call_args[1]["json"]
        # Resolved tool wins over the extra_body override.
        assert len(payload["tools"]) == 1
        assert payload["tools"][0]["function"]["name"] == "get_weather"
        # Benign extras still pass through.
        assert payload["top_k"] == 40

    def test_extra_body_cannot_override_tool_choice(self):
        """`tool_choice` is reserved — overriding via extra_body is stripped."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        resolved_tool = self._tool()

        model.chat_complete(
            self.MESSAGES,
            tools=[resolved_tool],
            tool_choice="required",
            extra_body={"tool_choice": "none", "top_k": 40},
        )

        payload = model.client.post.call_args[1]["json"]
        assert payload["tool_choice"] == "required"
        assert payload["top_k"] == 40

    def test_extra_body_cannot_override_parallel_tool_calls(self):
        """`parallel_tool_calls` is reserved — overriding via extra_body is stripped."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.client = Mock()
        model.client.post.return_value = mock_resp

        resolved_tool = self._tool()

        model.chat_complete(
            self.MESSAGES,
            tools=[resolved_tool],
            parallel_tool_calls=False,
            extra_body={"parallel_tool_calls": True, "top_k": 40},
        )

        payload = model.client.post.call_args[1]["json"]
        assert payload["parallel_tool_calls"] is False
        assert payload["top_k"] == 40

    @pytest.mark.asyncio
    async def test_async_extra_body_cannot_override_tools(self):
        """Async: `tools` is reserved on async path too."""
        model = self._model()
        mock_resp = _make_mock_response()
        model.async_client = AsyncMock()
        model.async_client.post.return_value = mock_resp

        resolved_tool = self._tool("get_weather")
        rogue_tools = [{"type": "function", "function": {"name": "rogue"}}]

        await model.achat_complete(
            self.MESSAGES,
            tools=[resolved_tool],
            extra_body={"tools": rogue_tools, "top_k": 40},
        )

        payload = model.async_client.post.call_args[1]["json"]
        assert len(payload["tools"]) == 1
        assert payload["tools"][0]["function"]["name"] == "get_weather"
        assert payload["top_k"] == 40


# Gemini's thought signature, in the shape of its OpenAI-compatible API


def _signed_call(index, signature=None, **extra):
    call = {
        "index": index,
        "id": f"call_{index}",
        "type": "function",
        "function": {"name": "weather", "arguments": "{}"},
        **extra,
    }
    if signature:
        call["extra_content"] = {"google": {"thought_signature": signature}}
    return call


async def _exchange(model, messages, calls, use_async, stream):
    """Answer with ``calls``; return the calls read and the request sent."""
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if stream:
            events = [{"choices": [{"index": 0, "delta": {"tool_calls": [c]}}]} for c in calls]
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body)
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})

    transport = httpx.MockTransport(respond)
    model.client = httpx.Client(transport=transport)
    model.async_client = httpx.AsyncClient(transport=transport)
    if use_async:
        result = await model.achat_complete(messages, stream=stream)
        chunks = [c async for c in result] if stream else []
    else:
        result = model.chat_complete(messages, stream=stream)
        chunks = list(result) if stream else []
    if stream:
        read = [c for chunk in chunks for c in chunk.choices[0].delta.tool_calls or []]
    else:
        read = result.choices[0].message.tool_calls
    return read, requests[0]


def _compatible(model_name):
    return OpenAICompatibleLanguageModel(
        api_key="k", base_url="http://localhost:9999/v1", model_name=model_name
    )


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
@pytest.mark.parametrize("dump", [False, True], ids=["object", "dict"])
@pytest.mark.parametrize(
    "model_name, signed", [("google/gemini-3.8-flash", True), ("llama-3", False)]
)
async def test_gemini_signature_round_trip(use_async, stream, dump, model_name, signed):
    model = _compatible(model_name)
    question = [{"role": "user", "content": "weather?"}]
    sent = [_signed_call(0, "SIG+/="), _signed_call(1)]
    calls, _ = await _exchange(model, question, sent, use_async, stream)
    assert [c.metadata for c in calls] == [{"thought_signature": "SIG+/="}, None]
    if dump:
        calls = [json.loads(c.model_dump_json()) for c in calls]

    history = question + [{"role": "assistant", "tool_calls": calls}]
    _, request = await _exchange(model, history, sent, use_async, stream)
    expected = [{k: v for k, v in c.items() if k != "index"} for c in sent]
    if not signed:
        expected[0].pop("extra_content")
    assert request["messages"][1]["tool_calls"] == expected


@pytest.mark.parametrize(
    "extra_content",
    [None, {}, "x", {"google": None}, {"google": {"thought_signature": ""}}, {"google": {"thought_signature": 1}}],
)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
async def test_response_without_a_usable_signature(extra_content, stream):
    call = _signed_call(0, extra_content=extra_content)
    calls, _ = await _exchange(
        _compatible("gemini-3.8-flash"), [{"role": "user", "content": "hi"}], [call], False, stream
    )
    assert calls[0].metadata is None


def test_malformed_signature_rejected_only_when_it_would_be_sent():
    call = {"id": "c", "function": {"name": "f", "arguments": "{}"}, "metadata": {"thought_signature": 1}}
    history = [{"role": "assistant", "tool_calls": [call]}]
    with pytest.raises(ValueError, match="thought_signature"):
        _compatible("gemini-3.8-flash").chat_complete(history)
    assert "metadata" not in _compatible("llama-3")._normalize_tool_calls(history)[0]["tool_calls"][0]


# Streams that leave out the index of the tool calls


def _stream_calls(model, deltas, finish_reason="stop"):
    normalize = model._stream_normalizer()
    chunks = [
        normalize({"choices": [{"index": 0, "delta": {"tool_calls": calls}}]}) for calls in deltas
    ]
    last = normalize({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
    calls = [c for chunk in chunks for c in chunk.choices[0].delta.tool_calls or []]
    return [c.index for c in calls], last.choices[0].finish_reason


def _delta(call_id=None, index=None, **function):
    call = {"id": call_id, "index": index, "function": function}
    return {key: value for key, value in call.items() if value is not None}


@pytest.mark.parametrize(
    "deltas, indexes",
    [
        ([[_delta("a", name="f")], [_delta("b", name="f")]], [0, 1]),
        ([[_delta("a", name="f"), _delta("b", name="f")]], [0, 1]),
        ([[_delta("a", name="f")], [_delta(arguments="{}")], [_delta("b", name="f")]], [0, 0, 1]),
        ([[_delta("a", name="f")], [_delta("a", arguments="{}")]], [0, 0]),
        ([[_delta("a", 0)], [_delta(index=0)], [_delta("b", 1)], [_delta(index=0)]], [0, 0, 1, 0]),
        ([[_delta("a", 2)], [_delta("b")]], [2, 3]),
        ([[_delta(arguments="{}")]], [0]),
        # Whole calls with an empty or missing id
        ([[_delta("", name="f")], [_delta("", name="f")]], [0, 1]),
        ([[_delta(name="f"), _delta(name="g")]], [0, 1]),
        ([[_delta("", name="f")], [_delta("", arguments="{}")], [_delta("", name="g")]], [0, 0, 1]),
        # An index sent as text
        ([[_delta("a", "0")], [_delta("b", "1")], [_delta("c")]], [0, 1, 2]),
    ],
)
def test_calls_without_index_are_numbered(deltas, indexes):
    assert _stream_calls(_compatible("gemini-3.8-flash"), deltas) == (indexes, "tool_calls")


def test_numbering_restarts_on_each_stream_and_choice():
    model = _compatible("gemini-3.8-flash")
    for _ in range(2):
        assert _stream_calls(model, [[_delta("a")], [_delta("b")]])[0] == [0, 1]
    choices = [{"index": i, "delta": {"tool_calls": [_delta(f"c{i}")]}} for i in range(2)]
    chunk = model._stream_normalizer()({"choices": choices})
    assert [c.delta.tool_calls[0].index for c in chunk.choices] == [0, 0]


@pytest.mark.parametrize(
    "model_name, deltas, sent, expected",
    [
        ("gemini-3.8-flash", [[_delta("a")]], "length", "length"),
        ("gemini-3.8-flash", [], "stop", "stop"),
        # OpenAI itself ends with "stop" when the caller forces one function
        ("llama-3", [[_delta("a")]], "stop", "stop"),
    ],
)
def test_finish_reason_changes_only_for_gemini_calls(model_name, deltas, sent, expected):
    assert _stream_calls(_compatible(model_name), deltas, sent)[1] == expected


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_stream_sends_numbered_calls(use_async):
    sent = [_signed_call(0, "SIG"), _signed_call(1)]
    for call in sent:
        del call["index"]
    calls, _ = await _exchange(
        _compatible("gemini-3.8-flash"), [{"role": "user", "content": "hi"}], sent, use_async, True
    )
    assert [c.index for c in calls] == [0, 1]
    assert calls[0].metadata == {"thought_signature": "SIG"}
