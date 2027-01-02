"""Tests for the OpenAI-compatible provider profiles system."""

import os
import warnings
from unittest.mock import Mock, patch

import pytest

from esperanto.common_types import ProviderCapabilityError
from esperanto.factory import AIFactory
from esperanto.providers.llm.profiles import (
    _USER_PROFILES,
    BUILTIN_PROFILES,
    OpenAICompatibleProfile,
    get_all_profile_names,
    get_profile,
    register_profile,
)


@pytest.fixture(autouse=True)
def _clean_user_profiles():
    """Ensure user profiles are clean for each test."""
    _USER_PROFILES.clear()
    yield
    _USER_PROFILES.clear()


# =============================================================================
# Profile dataclass tests
# =============================================================================


class TestOpenAICompatibleProfile:
    def test_profile_is_frozen(self):
        profile = OpenAICompatibleProfile(
            name="test", base_url="http://localhost", api_key_env="TEST_KEY", default_model="m"
        )
        with pytest.raises(AttributeError):
            profile.name = "changed"

    def test_defaults(self):
        profile = OpenAICompatibleProfile(
            name="test", base_url="http://localhost", api_key_env="TEST_KEY", default_model="m"
        )
        assert profile.base_url_env is None
        assert profile.supports_response_format is True
        assert profile.supports_stream_usage is False
        assert profile.model_prefix_filter is None
        assert profile.owned_by is None
        assert profile.display_name is None


# =============================================================================
# Profile registry tests
# =============================================================================


class TestProfileRegistry:
    def test_builtin_profiles_exist(self):
        assert "deepseek" in BUILTIN_PROFILES
        assert "siliconflow" in BUILTIN_PROFILES
        assert "xai" in BUILTIN_PROFILES
        assert "novita" in BUILTIN_PROFILES
        assert "lokutor" in BUILTIN_PROFILES
        assert "edenai" in BUILTIN_PROFILES

    def test_get_builtin_profile(self):
        profile = get_profile("deepseek")
        assert profile is not None
        assert profile.name == "deepseek"
        assert profile.supports_stream_usage is False
        assert profile.base_url == "https://api.deepseek.com/v1"
        assert profile.api_key_env == "DEEPSEEK_API_KEY"
        assert profile.default_model_for("language") == "deepseek-chat"

    def test_get_siliconflow_profile(self):
        profile = get_profile("siliconflow")
        assert profile is not None
        assert profile.name == "siliconflow"
        assert profile.base_url == "https://api.siliconflow.com/v1"
        assert profile.api_key_env == "SILICONFLOW_API_KEY"
        assert profile.base_url_env == "SILICONFLOW_BASE_URL"
        assert profile.default_model_for("language") == "deepseek-ai/DeepSeek-V3.1-Terminus"
        assert profile.display_name == "SiliconFlow"

    def test_get_xai_profile(self):
        profile = get_profile("xai")
        assert profile is not None
        assert profile.supports_response_format is False
        assert profile.supports_stream_usage is True
        assert profile.model_prefix_filter == "grok"
        minimax = get_profile("minimax")
        assert minimax is not None
        assert minimax.supports_stream_usage is True

    def test_get_dashscope_profile(self):
        profile = get_profile("dashscope")
        assert profile is not None
        assert profile.name == "dashscope"
        assert profile.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
        assert profile.api_key_env == "DASHSCOPE_API_KEY"
        assert profile.default_model_for("language") == "qwen-plus"

    def test_get_novita_profile(self):
        profile = get_profile("novita")
        assert profile is not None
        assert profile.name == "novita"
        assert profile.base_url == "https://api.novita.ai/openai"
        assert profile.api_key_env == "NOVITA_API_KEY"
        assert profile.default_model_for("language") == "moonshotai/kimi-k2.5"

    def test_get_ppq_profile(self):
        profile = get_profile("ppq")
        assert profile is not None
        assert profile.name == "ppq"
        assert profile.base_url == "https://api.ppq.ai/v1"
        assert profile.api_key_env == "PPQ_API_KEY"
        assert profile.default_model_for("language") == "auto"
        assert profile.display_name == "PayPerQ"

    def test_ppq_is_multimodal(self):
        profile = get_profile("ppq")
        assert profile.capabilities == {
            "language",
            "embedding",
            "speech_to_text",
            "text_to_speech",
        }
        assert profile.default_model_for("embedding") == "openai/text-embedding-3-small"
        assert profile.default_model_for("speech_to_text") == "nova-3"
        assert profile.default_model_for("text_to_speech") == "deepgram_aura_2"

    def test_get_lokutor_profile(self):
        profile = get_profile("lokutor")
        assert profile is not None
        assert profile.name == "lokutor"
        assert profile.base_url == "https://api.lokutor.com/v1"
        assert profile.api_key_env == "LOKUTOR_API_KEY"
        assert profile.base_url_env == "LOKUTOR_BASE_URL"
        assert profile.default_model_for("speech_to_text") == "whisper-1"
        assert profile.default_model_for("text_to_speech") == "tts-1"
        assert profile.display_name == "Lokutor"

    def test_lokutor_is_multimodal(self):
        profile = get_profile("lokutor")
        assert profile.capabilities == {"speech_to_text", "text_to_speech"}

    def test_get_zai_profile(self):
        profile = get_profile("zai")
        assert profile is not None
        assert profile.name == "zai"
        assert profile.base_url == "https://api.z.ai/api/paas/v4"
        assert profile.api_key_env == "ZAI_API_KEY"
        assert profile.default_model_for("language") == "glm-5.2"
        assert profile.model_prefix_filter == "glm"

    def test_get_edenai_profile(self):
        profile = get_profile("edenai")
        assert profile is not None
        assert profile.name == "edenai"
        assert profile.base_url == "https://api.edenai.run/v3"
        assert profile.api_key_env == "EDENAI_API_KEY"
        assert profile.base_url_env == "EDENAI_BASE_URL"
        assert profile.default_model_for("language") == "gpt-5.5"
        assert profile.display_name == "Eden AI"
        assert profile.owned_by == "Eden AI"

    def test_edenai_serves_language_and_embedding_only(self):
        profile = get_profile("edenai")
        assert profile.capabilities == {"language", "embedding"}
        assert profile.default_model_for("embedding") == "mistral-embed"

    def test_get_unknown_profile_returns_none(self):
        assert get_profile("unknown-provider") is None

    def test_register_user_profile(self):
        profile = OpenAICompatibleProfile(
            name="together",
            base_url="https://api.together.xyz/v1",
            api_key_env="TOGETHER_API_KEY",
            default_model="meta-llama/Llama-3-70b-chat-hf",
        )
        register_profile(profile)
        assert get_profile("together") is profile

    def test_user_profile_overrides_builtin(self):
        custom = OpenAICompatibleProfile(
            name="deepseek",
            base_url="https://custom.deepseek.com/v1",
            api_key_env="CUSTOM_DEEPSEEK_KEY",
            default_model="deepseek-v3",
        )
        register_profile(custom)
        assert get_profile("deepseek") is custom
        assert get_profile("deepseek").base_url == "https://custom.deepseek.com/v1"

    def test_register_invalid_type_raises(self):
        with pytest.raises(TypeError):
            register_profile({"name": "bad"})

    def test_register_empty_name_raises(self):
        with pytest.raises(ValueError):
            register_profile(
                OpenAICompatibleProfile(
                    name="", base_url="http://x", api_key_env="X", default_model="m"
                )
            )

    def test_get_all_profile_names(self):
        names = get_all_profile_names()
        assert "deepseek" in names
        assert "siliconflow" in names
        assert "xai" in names
        assert "novita" in names
        assert "edenai" in names

    def test_get_all_profile_names_includes_user(self):
        register_profile(
            OpenAICompatibleProfile(
                name="custom", base_url="http://x", api_key_env="X", default_model="m"
            )
        )
        assert "custom" in get_all_profile_names()


# =============================================================================
# Factory integration tests
# =============================================================================


class TestFactoryIntegration:
    def test_create_language_with_deepseek_profile(self):
        model = AIFactory.create_language(
            "deepseek", "deepseek-chat", config={"api_key": "test-key"}
        )
        assert model.provider == "deepseek"
        assert model.base_url == "https://api.deepseek.com/v1"
        assert model.api_key == "test-key"

    def test_create_language_with_siliconflow_profile(self):
        model = AIFactory.create_language(
            "siliconflow", "deepseek-ai/DeepSeek-V3.1-Terminus", config={"api_key": "test-key"}
        )
        assert model.provider == "siliconflow"
        assert model.base_url == "https://api.siliconflow.com/v1"
        assert model.api_key == "test-key"

    def test_create_language_with_xai_profile(self):
        model = AIFactory.create_language(
            "xai", "grok-2-latest", config={"api_key": "test-key"}
        )
        assert model.provider == "xai"
        assert model.base_url == "https://api.x.ai/v1"
        assert model._response_format_unsupported is True

    def test_create_language_with_user_profile(self):
        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="together",
                base_url="https://api.together.xyz/v1",
                api_key_env="TOGETHER_API_KEY",
                default_model="meta-llama/Llama-3-70b-chat-hf",
            )
        )
        model = AIFactory.create_language(
            "together", "meta-llama/Llama-3-70b-chat-hf", config={"api_key": "test"}
        )
        assert model.provider == "together"
        assert model.base_url == "https://api.together.xyz/v1"

    def test_unknown_provider_falls_through(self):
        """Non-profile providers still use _provider_modules."""
        model = AIFactory.create_language(
            "openai", "gpt-4", config={"api_key": "test-key"}
        )
        assert model.provider == "openai"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            AIFactory.create_language("nonexistent", "model")

    def test_get_available_providers_includes_profiles(self):
        providers = AIFactory.get_available_providers()
        assert "deepseek" in providers["language"]
        assert "siliconflow" in providers["language"]
        assert "xai" in providers["language"]
        assert "novita" in providers["language"]
        assert "edenai" in providers["language"]
        assert "edenai" in providers["embedding"]
        # Class-based providers also present
        assert "openai" in providers["language"]
        assert "lokutor" in providers["speech_to_text"]
        assert "lokutor" in providers["text_to_speech"]

    def test_get_available_providers_includes_user_profiles(self):
        AIFactory.register_openai_compatible_profile(
            OpenAICompatibleProfile(
                name="fireworks",
                base_url="https://api.fireworks.ai/v1",
                api_key_env="FIREWORKS_API_KEY",
                default_model="llama-v3-70b",
            )
        )
        providers = AIFactory.get_available_providers()
        assert "fireworks" in providers["language"]


# =============================================================================
# Profile-based provider behavior tests
# =============================================================================


class TestProfileBehavior:
    def test_deepseek_default_model(self):
        model = AIFactory.create_language(
            "deepseek", "deepseek-chat", config={"api_key": "test-key"}
        )
        assert model._get_default_model() == "deepseek-chat"

    def test_siliconflow_default_model(self):
        model = AIFactory.create_language(
            "siliconflow", "deepseek-ai/DeepSeek-V3.1-Terminus", config={"api_key": "test-key"}
        )
        assert model._get_default_model() == "deepseek-ai/DeepSeek-V3.1-Terminus"

    def test_xai_default_model(self):
        model = AIFactory.create_language("xai", None, config={"api_key": "test-key"})
        assert model.get_model_name() == "grok-4.5"

    def test_deepseek_env_var_api_key(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("deepseek", "deepseek-chat")
            assert model.api_key == "env-key"

    def test_siliconflow_env_var_api_key(self):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("siliconflow", "deepseek-ai/DeepSeek-V3.1-Terminus")
            assert model.api_key == "env-key"

    def test_xai_env_var_api_key(self):
        with patch.dict(os.environ, {"XAI_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("xai", "grok-2-latest")
            assert model.api_key == "env-key"

    def test_deepseek_env_var_base_url(self):
        with patch.dict(
            os.environ,
            {"DEEPSEEK_API_KEY": "key", "DEEPSEEK_BASE_URL": "https://custom.deepseek.com"},
            clear=False,
        ):
            model = AIFactory.create_language("deepseek", "deepseek-chat")
            assert model.base_url == "https://custom.deepseek.com"

    def test_siliconflow_env_var_base_url(self):
        with patch.dict(
            os.environ,
            {
                "SILICONFLOW_API_KEY": "key",
                "SILICONFLOW_BASE_URL": "https://api.siliconflow.cn/v1",
            },
            clear=False,
        ):
            model = AIFactory.create_language("siliconflow", "deepseek-ai/DeepSeek-V3.1-Terminus")
            assert model.base_url == "https://api.siliconflow.cn/v1"

    def test_config_overrides_profile_defaults(self):
        model = AIFactory.create_language(
            "deepseek",
            "deepseek-chat",
            config={
                "api_key": "test-key",
                "base_url": "https://override.deepseek.com/v1",
            },
        )
        assert model.base_url == "https://override.deepseek.com/v1"

    def test_siliconflow_config_base_url_uses_cn_endpoint(self):
        model = AIFactory.create_language(
            "siliconflow",
            "deepseek-ai/DeepSeek-V3.1-Terminus",
            config={
                "api_key": "test-key",
                "base_url": "https://api.siliconflow.cn/v1",
            },
        )
        assert model.base_url == "https://api.siliconflow.cn/v1"

    def test_missing_api_key_raises_with_provider_name(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="DeepSeek API key not found"):
                AIFactory.create_language("deepseek", "deepseek-chat")

    def test_missing_siliconflow_api_key_raises_with_provider_name(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="SiliconFlow API key not found"):
                AIFactory.create_language("siliconflow", "deepseek-ai/DeepSeek-V3.1-Terminus")

    def test_missing_xai_api_key_raises_with_provider_name(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="XAI API key not found"):
                AIFactory.create_language("xai", "grok-2-latest")

    def test_dashscope_creation(self):
        model = AIFactory.create_language(
            "dashscope", "qwen-plus", config={"api_key": "test-key"}
        )
        assert model.provider == "dashscope"
        assert model.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
        assert model._get_default_model() == "qwen-plus"

    def test_dashscope_env_var(self):
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("dashscope", "qwen-max")
            assert model.api_key == "env-key"

    def test_dashscope_missing_api_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="DashScope API key not found"):
                AIFactory.create_language("dashscope", "qwen-plus")

    def test_novita_creation(self):
        model = AIFactory.create_language(
            "novita", "moonshotai/kimi-k2.5", config={"api_key": "test-key"}
        )
        assert model.provider == "novita"
        assert model.base_url == "https://api.novita.ai/openai"
        assert model._get_default_model() == "moonshotai/kimi-k2.5"

    def test_novita_env_var(self):
        with patch.dict(os.environ, {"NOVITA_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("novita", "moonshotai/kimi-k2.5")
            assert model.api_key == "env-key"

    @pytest.fixture
    def isolate_edenai_env(self):
        """Drop EDENAI_* so the default-URL assertions do not depend on the shell.

        A developer with EDENAI_BASE_URL set to the EU endpoint would otherwise
        see test_edenai_creation fail. The override tests below set the
        variables themselves inside the fixture's clean environment.
        """
        with patch.dict(
            os.environ,
            {k: v for k, v in os.environ.items() if not k.startswith("EDENAI_")},
            clear=True,
        ):
            yield

    def test_edenai_creation(self, isolate_edenai_env):
        model = AIFactory.create_language(
            "edenai", "gpt-5.5", config={"api_key": "test-key"}
        )
        assert model.provider == "edenai"
        assert model.base_url == "https://api.edenai.run/v3"
        assert model._get_default_model() == "gpt-5.5"

    def test_edenai_env_var(self, isolate_edenai_env):
        with patch.dict(os.environ, {"EDENAI_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("edenai", "gpt-5.5")
            assert model.api_key == "env-key"

    def test_edenai_defaults_apply_when_no_model_is_passed(self, isolate_edenai_env):
        """A caller who passes no model gets the profile default, per modality."""
        language = AIFactory.create_language(
            "edenai", None, config={"api_key": "test-key"}
        )
        embedding = AIFactory.create_embedding(
            "edenai", None, config={"api_key": "test-key"}
        )
        assert language.get_model_name() == "gpt-5.5"
        assert embedding.get_model_name() == "mistral-embed"

    def test_edenai_eu_endpoint_override(self, isolate_edenai_env):
        """EDENAI_BASE_URL switches to the EU endpoint, same key and ids."""
        with patch.dict(
            os.environ,
            {
                "EDENAI_API_KEY": "env-key",
                "EDENAI_BASE_URL": "https://api.eu.edenai.run/v3",
            },
            clear=False,
        ):
            model = AIFactory.create_language("edenai", "gpt-5.5")
            assert model.base_url == "https://api.eu.edenai.run/v3"

    def test_novita_missing_api_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Novita API key not found"):
                AIFactory.create_language("novita", "moonshotai/kimi-k2.5")

    def test_minimax_creation(self):
        model = AIFactory.create_language(
            "minimax", "MiniMax-M3", config={"api_key": "test-key"}
        )
        assert model.provider == "minimax"
        assert model.base_url == "https://api.minimax.io/v1"
        assert model._get_default_model() == "MiniMax-M3"

    def test_minimax_env_var(self):
        with patch.dict(os.environ, {"MINIMAX_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("minimax", "MiniMax-M3")
            assert model.api_key == "env-key"

    def test_minimax_missing_api_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="MiniMax API key not found"):
                AIFactory.create_language("minimax", "MiniMax-M3")

    def test_zai_creation(self):
        model = AIFactory.create_language(
            "zai", "glm-5.2", config={"api_key": "test-key"}
        )
        assert model.provider == "zai"
        assert model.base_url == "https://api.z.ai/api/paas/v4"
        assert model._get_default_model() == "glm-5.2"

    def test_zai_env_var(self):
        with patch.dict(os.environ, {"ZAI_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("zai", "glm-5.2")
            assert model.api_key == "env-key"

    def test_zai_env_var_base_url(self):
        with patch.dict(
            os.environ,
            {"ZAI_API_KEY": "key", "ZAI_BASE_URL": "https://custom.z.ai/api/paas/v4"},
            clear=False,
        ):
            model = AIFactory.create_language("zai", "glm-5.2")
            assert model.base_url == "https://custom.z.ai/api/paas/v4"

    def test_zai_missing_api_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match=r"Z\.ai API key not found"):
                AIFactory.create_language("zai", "glm-5.2")

    def test_ppq_creation(self):
        model = AIFactory.create_language(
            "ppq", "gpt-5.4-mini", config={"api_key": "test-key"}
        )
        assert model.provider == "ppq"
        assert model.base_url == "https://api.ppq.ai/v1"
        assert model._get_default_model() == "auto"

    def test_ppq_env_var(self):
        with patch.dict(os.environ, {"PPQ_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_language("ppq", "claude-sonnet-5")
            assert model.api_key == "env-key"

    def test_ppq_env_var_base_url(self):
        with patch.dict(
            os.environ,
            {"PPQ_API_KEY": "key", "PPQ_BASE_URL": "https://proxy.ppq.ai"},
            clear=False,
        ):
            model = AIFactory.create_language("ppq", "auto")
            assert model.base_url == "https://proxy.ppq.ai"

    def test_ppq_missing_api_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="PayPerQ API key not found"):
                AIFactory.create_language("ppq", "auto")

    def test_ppq_embedding_creation(self):
        with patch.dict(os.environ, {"PPQ_API_KEY": "key"}, clear=False):
            model = AIFactory.create_embedding("ppq", None)
        assert model.provider == "ppq"
        assert model.base_url == "https://api.ppq.ai/v1"
        assert model.model_name == "openai/text-embedding-3-small"

    def test_ppq_stt_creation(self):
        with patch.dict(os.environ, {"PPQ_API_KEY": "key"}, clear=False):
            model = AIFactory.create_speech_to_text("ppq", None)
        assert model.provider == "ppq"
        assert model.base_url == "https://api.ppq.ai/v1"
        assert model.model_name == "nova-3"

    def test_ppq_tts_creation(self):
        with patch.dict(os.environ, {"PPQ_API_KEY": "key"}, clear=False):
            model = AIFactory.create_text_to_speech("ppq", None)
        assert model.provider == "ppq"
        assert model.base_url == "https://api.ppq.ai/v1"
        assert model.model_name == "deepgram_aura_2"

    def test_lokutor_stt_creation(self):
        with patch.dict(os.environ, {"LOKUTOR_API_KEY": "key"}, clear=False):
            model = AIFactory.create_speech_to_text("lokutor", None)
        assert model.provider == "lokutor"
        assert model.base_url == "https://api.lokutor.com/v1"
        assert model.model_name == "whisper-1"

    def test_lokutor_tts_creation(self):
        with patch.dict(os.environ, {"LOKUTOR_API_KEY": "key"}, clear=False):
            model = AIFactory.create_text_to_speech("lokutor", None)
        assert model.provider == "lokutor"
        assert model.base_url == "https://api.lokutor.com/v1"
        assert model.model_name == "tts-1"

    def test_lokutor_env_var(self):
        with patch.dict(os.environ, {"LOKUTOR_API_KEY": "env-key"}, clear=False):
            model = AIFactory.create_speech_to_text("lokutor", None)
        assert model.api_key == "env-key"

    def test_lokutor_env_var_base_url(self):
        with patch.dict(
            os.environ,
            {"LOKUTOR_API_KEY": "key", "LOKUTOR_BASE_URL": "https://custom.lokutor.com/v1"},
            clear=False,
        ):
            model = AIFactory.create_speech_to_text("lokutor", None)
        assert model.base_url == "https://custom.lokutor.com/v1"

    def test_lokutor_missing_api_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Lokutor API key not found"):
                AIFactory.create_speech_to_text("lokutor", None)

    def test_lokutor_does_not_support_language_or_embedding(self):
        with pytest.raises(ProviderCapabilityError):
            AIFactory.create_language("lokutor", "m")
        with pytest.raises(ProviderCapabilityError):
            AIFactory.create_embedding("lokutor", "m")

    def test_xai_response_format_stripped(self):
        model = AIFactory.create_language(
            "xai",
            "grok-2-latest",
            config={"api_key": "test-key", "structured": {"type": "json_object"}},
        )
        kwargs = model._get_api_kwargs()
        assert "response_format" not in kwargs

    def test_model_prefix_filter(self):
        """xAI profile filters models to grok-* prefix."""
        model = AIFactory.create_language(
            "xai", "grok-2-latest", config={"api_key": "test-key"}
        )
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "grok-2-latest", "owned_by": "xai"},
                {"id": "grok-beta", "owned_by": "xai"},
                {"id": "some-other-model", "owned_by": "xai"},
            ]
        }
        mock_client = Mock()
        mock_client.get.return_value = mock_response
        model.client = mock_client

        models = model._get_models()
        assert len(models) == 2
        assert all(m.id.startswith("grok") for m in models)
        assert all(m.owned_by == "X.AI" for m in models)

    def test_zai_model_prefix_filter(self):
        """Z.ai profile filters models to glm-* prefix."""
        model = AIFactory.create_language(
            "zai", "glm-5.2", config={"api_key": "test-key"}
        )
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "glm-5.2", "owned_by": "zai"},
                {"id": "glm-4.5-flash", "owned_by": "zai"},
                {"id": "some-other-model", "owned_by": "zai"},
            ]
        }
        mock_client = Mock()
        mock_client.get.return_value = mock_response
        model.client = mock_client

        models = model._get_models()
        assert len(models) == 2
        assert all(m.id.startswith("glm") for m in models)
        assert all(m.owned_by == "Z.ai" for m in models)


# =============================================================================
# Deprecated wrapper tests
# =============================================================================


class TestDeprecatedWrappers:
    def test_deepseek_direct_import_warns(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            from esperanto.providers.llm.deepseek import DeepSeekLanguageModel

            DeepSeekLanguageModel(api_key="test-key")
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1
            assert "deprecated" in str(deprecation_warnings[0].message).lower()

    def test_xai_direct_import_warns(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            from esperanto.providers.llm.xai import XAILanguageModel

            XAILanguageModel(api_key="test-key")
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert len(deprecation_warnings) >= 1
            assert "deprecated" in str(deprecation_warnings[0].message).lower()

    def test_deprecated_deepseek_still_works(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from esperanto.providers.llm.deepseek import DeepSeekLanguageModel

            model = DeepSeekLanguageModel(api_key="test-key")
            assert model.provider == "deepseek"
            assert model.base_url == "https://api.deepseek.com/v1"

    def test_deprecated_xai_still_works(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from esperanto.providers.llm.xai import XAILanguageModel

            model = XAILanguageModel(api_key="test-key")
            assert model.provider == "xai"
            assert model.base_url == "https://api.x.ai/v1"
