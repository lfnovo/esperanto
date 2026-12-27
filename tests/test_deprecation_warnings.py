#!/usr/bin/env python3
"""Tests for deprecation warnings for the 3.0 migration."""

import os
import subprocess
import sys
import warnings
from unittest.mock import MagicMock, patch

import pytest

from esperanto import AIFactory, OpenAICompatibleProfile
from esperanto.common_types import Message, Model
from esperanto.providers.embedding.base import EmbeddingModel
from esperanto.providers.llm.base import LanguageModel
from esperanto.providers.llm.deepseek import DeepSeekLanguageModel
from esperanto.providers.llm.xai import XAILanguageModel
from esperanto.providers.reranker.base import RerankerModel
from esperanto.providers.stt.base import SpeechToTextModel
from esperanto.providers.tts.base import TextToSpeechModel


def test_private_config_warning_visible_to_scripts(tmp_path):
    """Default filters show DeprecationWarning only when attributed to __main__."""
    script = tmp_path / "construct.py"
    script.write_text(
        "from esperanto.providers.llm.openai import OpenAILanguageModel\n"
        "from esperanto.providers.embedding.openai_compatible import OpenAICompatibleEmbeddingModel\n"
        "OpenAILanguageModel(model_name='test', api_key='test', _config={})\n"
        "OpenAICompatibleEmbeddingModel(model_name='test', base_url='https://example.invalid', "
        "api_key='test', _config={})\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("PYTHONWARNINGS", None)
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True, env=env, timeout=60
    )
    for line in (3, 4):
        assert f"construct.py:{line}: DeprecationWarning: The ignored _config=" in result.stderr


@pytest.mark.parametrize(
    "alias, replacement",
    [
        ("create_llm", "create_language"),
        ("create_stt", "create_speech_to_text"),
        ("create_tts", "create_text_to_speech"),
    ],
)
def test_factory_alias(alias, replacement):
    with patch.object(AIFactory, replacement) as factory:
        with pytest.warns(DeprecationWarning, match=rf"3\.0.*{replacement}"):
            assert getattr(AIFactory, alias)("openai", "model") is factory.return_value


@pytest.mark.parametrize("key", ["api_key", "base_url"])
def test_direct_tts_options(key):
    with patch.object(AIFactory, "_import_provider_class") as factory:
        factory.return_value = MagicMock()
        with pytest.warns(DeprecationWarning, match=rf"3\.0.*config=.*{key}"):
            AIFactory.create_text_to_speech("openai", "tts-1", **{key: "value"})
        assert factory.return_value.call_args.kwargs["config"][key] == "value"


def test_profile_default_model():
    with pytest.warns(DeprecationWarning, match=r"3\.0.*default_models.*language"):
        profile = OpenAICompatibleProfile(
            name="test",
            base_url="https://example.org",
            api_key_env="TEST_API_KEY",
            default_model="model",
        )
    assert profile.default_model_for("language") == "model"


@pytest.mark.parametrize(
    "provider, shim",
    [
        ("deepseek", DeepSeekLanguageModel),
        ("xai", XAILanguageModel),
    ],
)
def test_provider_shims(provider, shim):
    with pytest.warns(
        DeprecationWarning, match=rf"3\.0.*AIFactory.create_language.*{provider}"
    ):
        model = shim(api_key="test-key")
    assert model.provider == provider


@pytest.mark.parametrize("provider", ["cohere", "jina", "voyage"])
def test_reranker_score_normalization_default(provider):
    with patch.object(RerankerModel, "_create_http_clients"):
        with pytest.warns(DeprecationWarning, match=r"3\.0.*normalize_scores") as caught:
            AIFactory.create_reranker(provider, "test", config={"api_key": "test"})
    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_reranker_score_warning_visible_to_scripts(tmp_path):
    script = tmp_path / "rerank.py"
    script.write_text(
        "from esperanto.providers.reranker.cohere import CohereRerankerModel\n"
        "CohereRerankerModel(model_name='test', api_key='test')\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("PYTHONWARNINGS", None)
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True, env=env, timeout=60
    )
    assert "rerank.py:2: DeprecationWarning: Implicit reranker score normalization" in result.stderr


def test_function_call_warns_only_on_access():
    call = {"name": "search", "arguments": "{}"}
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        message = Message(role="assistant", function_call=call)
        assert message.model_dump()["function_call"] == call
    with pytest.warns(DeprecationWarning, match=r"3\.0.*tool_calls"):
        assert message.function_call == call


class TestLanguageModelDeprecation:
    """Test deprecation warnings for LanguageModel.models property."""

    def test_models_property_deprecated(self):
        """Test that .models property emits deprecation warning."""

        # Create a test implementation
        class TestLLM(LanguageModel):
            def _get_models(self):
                return [Model(id="test-model", owned_by="test")]

            @property
            def provider(self):
                return "test"

            def _get_default_model(self):
                return "test-model"

            def chat_complete(self, messages, **kwargs):
                pass

            async def achat_complete(self, messages, **kwargs):
                pass

            def to_langchain(self):
                pass

        model = TestLLM(model_name="test")

        # Check that accessing .models raises a deprecation warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()
            assert "3.0" in str(w[0].message)
            assert "AIFactory.get_provider_models" in str(w[0].message)

    def test_models_property_still_works(self):
        """Test that .models property still returns correct data."""

        class TestLLM(LanguageModel):
            def _get_models(self):
                return [
                    Model(id="model1", owned_by="test"),
                    Model(id="model2", owned_by="test"),
                ]

            @property
            def provider(self):
                return "test"

            def _get_default_model(self):
                return "test-model"

            def chat_complete(self, messages, **kwargs):
                pass

            async def achat_complete(self, messages, **kwargs):
                pass

            def to_langchain(self):
                pass

        model = TestLLM(model_name="test")

        # Suppress warnings for this test
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models = model.models

            assert len(models) == 2
            assert models[0].id == "model1"
            assert models[1].id == "model2"


class TestEmbeddingModelDeprecation:
    """Test deprecation warnings for EmbeddingModel.models property."""

    def test_models_property_deprecated(self):
        """Test that .models property emits deprecation warning."""

        class TestEmbedding(EmbeddingModel):
            def _get_models(self):
                return [Model(id="test-embedding", owned_by="test")]

            @property
            def provider(self):
                return "test"

            def _get_default_model(self):
                return "test-model"

            def embed(self, texts, **kwargs):
                pass

            async def aembed(self, texts, **kwargs):
                pass

        model = TestEmbedding(model_name="test")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()
            assert "3.0" in str(w[0].message)
            assert "AIFactory.get_provider_models" in str(w[0].message)


class TestRerankerModelDeprecation:
    """Test deprecation warnings for RerankerModel.models property."""

    def test_models_property_deprecated(self):
        """Test that .models property emits deprecation warning."""

        class TestReranker(RerankerModel):
            def _get_models(self):
                return [Model(id="test-reranker", owned_by="test")]

            @property
            def provider(self):
                return "test"

            def _get_default_model(self):
                return "test-model"

            def rerank(self, query, documents, **kwargs):
                pass

            async def arerank(self, query, documents, **kwargs):
                pass

            def to_langchain(self):
                pass

        model = TestReranker(model_name="test")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()
            assert "3.0" in str(w[0].message)
            assert "AIFactory.get_provider_models" in str(w[0].message)


class TestSTTModelDeprecation:
    """Test deprecation warnings for SpeechToTextModel.models property."""

    def test_models_property_deprecated(self):
        """Test that .models property emits deprecation warning."""

        class TestSTT(SpeechToTextModel):
            def _get_models(self):
                return [Model(id="test-stt", owned_by="test")]

            @property
            def provider(self):
                return "test"

            def _get_default_model(self):
                return "test-model"

            def transcribe(self, audio_file, **kwargs):
                pass

            async def atranscribe(self, audio_file, **kwargs):
                pass

        model = TestSTT(model_name="test")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()
            assert "3.0" in str(w[0].message)
            assert "AIFactory.get_provider_models" in str(w[0].message)


class TestTTSModelDeprecation:
    """Test deprecation warnings for TextToSpeechModel.models property."""

    def test_models_property_deprecated(self):
        """Test that .models property emits deprecation warning."""

        class TestTTS(TextToSpeechModel):
            def _get_models(self):
                return [Model(id="test-tts", owned_by="test")]

            @property
            def provider(self):
                return "test"

            @property
            def available_voices(self):
                return {}

            def _get_default_model(self):
                return "test-model"

            def generate_speech(self, text, voice, **kwargs):
                pass

            async def agenerate_speech(self, text, voice, **kwargs):
                pass

        model = TestTTS(model_name="test")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()
            assert "3.0" in str(w[0].message)
            assert "AIFactory.get_provider_models" in str(w[0].message)


class TestDeprecationMessage:
    """Test the specific content of deprecation messages."""

    def test_deprecation_message_includes_provider_name(self):
        """Test that deprecation message includes the provider name."""

        class TestLLM(LanguageModel):
            def _get_models(self):
                return []

            @property
            def provider(self):
                return "custom-provider"

            def _get_default_model(self):
                return "test-model"

            def chat_complete(self, messages, **kwargs):
                pass

            async def achat_complete(self, messages, **kwargs):
                pass

            def to_langchain(self):
                pass

        model = TestLLM(model_name="test")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            message = str(w[0].message)
            assert "custom-provider" in message
            assert "AIFactory.get_provider_models('custom-provider')" in message

    def test_deprecation_message_recommends_alternative(self):
        """Test that deprecation message recommends AIFactory method."""

        class TestLLM(LanguageModel):
            def _get_models(self):
                return []

            @property
            def provider(self):
                return "test"

            def _get_default_model(self):
                return "test-model"

            def chat_complete(self, messages, **kwargs):
                pass

            async def achat_complete(self, messages, **kwargs):
                pass

            def to_langchain(self):
                pass

        model = TestLLM(model_name="test")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            message = str(w[0].message)
            assert "AIFactory.get_provider_models" in message
            assert "static" in message.lower() or "without creating provider instances" in message


class TestBackwardCompatibility:
    """Test that deprecated functionality still works for backward compatibility."""

    def test_old_code_continues_to_work(self):
        """Test that existing code using .models still works (with warnings)."""

        class TestLLM(LanguageModel):
            def _get_models(self):
                return [
                    Model(id="gpt-4", owned_by="openai"),
                    Model(id="gpt-3.5-turbo", owned_by="openai"),
                ]

            @property
            def provider(self):
                return "openai"

            def _get_default_model(self):
                return "gpt-4"

            def chat_complete(self, messages, **kwargs):
                pass

            async def achat_complete(self, messages, **kwargs):
                pass

            def to_langchain(self):
                pass

        model = TestLLM(model_name="gpt-4")

        # Old code pattern that should still work
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # This is how users currently access models
            available_models = model.models
            model_ids = [m.id for m in available_models]

            assert "gpt-4" in model_ids
            assert "gpt-3.5-turbo" in model_ids
            assert len(model_ids) == 2


class TestWarningStackLevel:
    """Test that warnings point to the correct code location."""

    def test_warning_points_to_user_code(self):
        """Test that warning stacklevel points to user's code, not library internals."""

        class TestLLM(LanguageModel):
            def _get_models(self):
                return []

            @property
            def provider(self):
                return "test"

            def _get_default_model(self):
                return "test-model"

            def chat_complete(self, messages, **kwargs):
                pass

            async def achat_complete(self, messages, **kwargs):
                pass

            def to_langchain(self):
                pass

        model = TestLLM(model_name="test")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.models

            assert len(w) == 1
            # The warning should have been raised from this test file, not from base.py
            assert "test_deprecation_warnings.py" in w[0].filename


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
