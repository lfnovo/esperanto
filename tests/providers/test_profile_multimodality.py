"""Multi-modality OpenAI-compatible profile tests (issue #230).

Profiles used to resolve only for ``create_language()``. These tests cover the
extension to embedding / STT / TTS: opt-in capabilities, per-modality defaults,
the profile-vs-class precedence (including the live xAI hybrid), the typed
capability error, and the "no default beats a wrong default" rule.
"""

import io
import json
import warnings

import httpx
import pytest

from esperanto.common_types import EsperantoError, ProviderCapabilityError
from esperanto.factory import AIFactory
from esperanto.providers.llm.profiles import (
    _USER_PROFILES,
    OpenAICompatibleProfile,
    get_profile_capabilities,
)


@pytest.fixture(autouse=True)
def _clean_user_profiles():
    _USER_PROFILES.clear()
    yield
    _USER_PROFILES.clear()


@pytest.fixture
def _env(monkeypatch):
    """Provide API keys the profiles below resolve from, without touching host env."""
    monkeypatch.setenv("MULTI_KEY", "k")
    monkeypatch.setenv("NODEF_KEY", "k")
    return monkeypatch


def _register(**kwargs) -> OpenAICompatibleProfile:
    profile = OpenAICompatibleProfile(**kwargs)
    AIFactory.register_openai_compatible_profile(profile)
    return profile


# =============================================================================
# Profile schema
# =============================================================================


class TestProfileSchema:
    def test_capabilities_default_is_language_only(self):
        p = OpenAICompatibleProfile(
            name="x", base_url="http://x/v1", api_key_env="X_KEY"
        )
        assert p.capabilities == {"language"}

    def test_default_models_default_empty(self):
        p = OpenAICompatibleProfile(
            name="x", base_url="http://x/v1", api_key_env="X_KEY"
        )
        assert p.default_models == {}
        assert p.default_model_for("language") is None

    def test_default_model_for_returns_declared(self):
        p = OpenAICompatibleProfile(
            name="x",
            base_url="http://x/v1",
            api_key_env="X_KEY",
            capabilities={"language", "embedding"},
            default_models={"language": "a", "embedding": "b"},
        )
        assert p.default_model_for("language") == "a"
        assert p.default_model_for("embedding") == "b"
        assert p.default_model_for("speech_to_text") is None

    def test_deprecated_default_model_folds_into_language(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            p = OpenAICompatibleProfile(
                name="x", base_url="http://x/v1", api_key_env="X_KEY", default_model="m"
            )
        assert p.default_model_for("language") == "m"
        assert any(issubclass(x.category, DeprecationWarning) for x in w)

    def test_explicit_default_models_wins_over_deprecated_alias(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = OpenAICompatibleProfile(
                name="x",
                base_url="http://x/v1",
                api_key_env="X_KEY",
                default_model="deprecated",
                default_models={"language": "explicit"},
            )
        assert p.default_model_for("language") == "explicit"

    def test_positional_construction_binds_default_model(self):
        # Back-compat: the 4th positional arg must still be default_model.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = OpenAICompatibleProfile("x", "http://x/v1", "X_KEY", "my-model")
        assert p.default_model_for("language") == "my-model"

    def test_invalid_capability_raises(self):
        with pytest.raises(ValueError, match="Unknown profile capabilities"):
            OpenAICompatibleProfile(
                name="x",
                base_url="http://x/v1",
                api_key_env="X_KEY",
                capabilities={"embeddng"},  # typo
            )

    def test_capabilities_and_default_models_are_immutable(self):
        p = OpenAICompatibleProfile(
            name="x",
            base_url="http://x/v1",
            api_key_env="X_KEY",
            capabilities={"language", "embedding"},
            default_models={"language": "a"},
        )
        assert isinstance(p.capabilities, frozenset)
        with pytest.raises((AttributeError, TypeError)):
            p.capabilities.add("speech_to_text")  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            p.default_models["language"] = "b"  # type: ignore[index]

    def test_builtins_do_not_warn_and_resolve_language_default(self, recwarn):
        # Re-importing built-ins must not emit deprecation noise; they use
        # default_models now, not default_model.
        from esperanto.providers.llm.profiles import get_profile

        p = get_profile("deepseek")
        assert p.default_model_for("language") == "deepseek-chat"
        assert p.default_model is None
        assert not [x for x in recwarn.list if issubclass(x.category, DeprecationWarning)]


# =============================================================================
# Exception hierarchy (seeds #227)
# =============================================================================


class TestExceptionHierarchy:
    def test_capability_error_is_esperanto_error(self):
        assert issubclass(ProviderCapabilityError, EsperantoError)
        assert issubclass(EsperantoError, Exception)


# =============================================================================
# get_profile_capabilities + get_available_providers
# =============================================================================


class TestCapabilityDiscovery:
    def test_builtins_are_language_only(self):
        caps = get_profile_capabilities()
        for name in ("deepseek", "xai", "dashscope", "minimax", "novita"):
            assert caps[name] == {"language"}

    def test_siliconflow_declares_embedding_and_speech_to_text(self):
        caps = get_profile_capabilities()
        assert caps["siliconflow"] == {"language", "embedding", "speech_to_text"}

    def test_available_providers_merges_by_capability(self, _env):
        _register(
            name="multi",
            base_url="http://localhost:9/v1",
            api_key_env="MULTI_KEY",
            capabilities={"language", "embedding"},
            default_models={"language": "l", "embedding": "e"},
        )
        providers = AIFactory.get_available_providers()
        assert "multi" in providers["language"]
        assert "multi" in providers["embedding"]
        assert "multi" not in providers["speech_to_text"]
        assert "multi" not in providers["text_to_speech"]

    def test_chat_only_profile_absent_from_embedding_matrix(self):
        providers = AIFactory.get_available_providers()
        assert "deepseek" in providers["language"]
        assert "deepseek" not in providers["embedding"]


# =============================================================================
# Factory resolution across modalities
# =============================================================================


class TestFactoryResolution:
    @pytest.mark.parametrize(
        "modality, create, default_key, default_val",
        [
            ("embedding", AIFactory.create_embedding, "embedding", "m-emb"),
            (
                "speech_to_text",
                AIFactory.create_speech_to_text,
                "speech_to_text",
                "m-stt",
            ),
            (
                "text_to_speech",
                AIFactory.create_text_to_speech,
                "text_to_speech",
                "m-tts",
            ),
        ],
    )
    def test_profile_resolves_for_declared_modality(
        self, _env, modality, create, default_key, default_val
    ):
        _register(
            name="multi",
            base_url="http://localhost:9/v1",
            api_key_env="MULTI_KEY",
            capabilities={modality},
            default_models={default_key: default_val},
        )
        model = create("multi", None)
        assert type(model).__name__.startswith("OpenAICompatible")
        assert model.base_url == "http://localhost:9/v1"
        assert model.model_name == default_val

    def test_undeclared_modality_without_class_raises_capability_error(self, _env):
        _register(
            name="chatonly",
            base_url="http://localhost:9/v1",
            api_key_env="MULTI_KEY",
            capabilities={"language"},
            default_models={"language": "l"},
        )
        with pytest.raises(ProviderCapabilityError):
            AIFactory.create_embedding("chatonly", "whatever")

    def test_deepseek_embedding_raises_capability_error(self):
        with pytest.raises(ProviderCapabilityError):
            AIFactory.create_embedding("deepseek", "x")

    def test_no_default_beats_wrong_default(self, _env):
        _register(
            name="nodef",
            base_url="http://localhost:9/v1",
            api_key_env="NODEF_KEY",
            capabilities={"embedding"},
            default_models={},  # declares embedding but no default
        )
        with pytest.raises(ValueError, match="no default model"):
            AIFactory.create_embedding("nodef", None)

    def test_no_default_but_explicit_model_ok(self, _env):
        _register(
            name="nodef",
            base_url="http://localhost:9/v1",
            api_key_env="NODEF_KEY",
            capabilities={"embedding"},
            default_models={},
        )
        model = AIFactory.create_embedding("nodef", "user-model")
        assert model.model_name == "user-model"


# =============================================================================
# Hybrid provider: xAI is a language profile AND a first-class TTS class
# =============================================================================


class TestDirectConstructionGate:
    def test_direct_embedding_with_language_only_profile_raises(self, monkeypatch):
        # Constructing the adapter directly (bypassing the factory) with a
        # language-only profile must still be rejected at the boundary.
        monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
        from esperanto.providers.embedding.openai_compatible import (
            OpenAICompatibleEmbeddingModel,
        )

        with pytest.raises(ProviderCapabilityError):
            OpenAICompatibleEmbeddingModel(
                model_name="m", config={"_profile_name": "deepseek"}
            )


class TestProviderIdentity:
    def test_profile_backed_embedding_reports_profile_name(self, _env):
        _register(
            name="multi",
            base_url="http://localhost:9/v1",
            api_key_env="MULTI_KEY",
            capabilities={"embedding"},
            default_models={"embedding": "e"},
        )
        model = AIFactory.create_embedding("multi", None)
        assert model.provider == "multi"

    def test_plain_openai_compatible_embedding_reports_generic(self, monkeypatch):
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:9/v1")
        model = AIFactory.create_embedding("openai-compatible", "m")
        assert model.provider == "openai-compatible"


class TestRequiresApiKey:
    def test_no_auth_profile_defaults_key(self, monkeypatch):
        # A requires_api_key=False profile with no key set constructs fine.
        monkeypatch.delenv("NOAUTH_KEY", raising=False)
        _register(
            name="noauth",
            base_url="http://localhost:9/v1",
            api_key_env="NOAUTH_KEY",
            capabilities={"language"},
            default_models={"language": "m"},
            requires_api_key=False,
        )
        model = AIFactory.create_language("noauth", "m")
        assert model.api_key == "not-required"

    def test_requires_key_profile_still_raises(self, monkeypatch):
        monkeypatch.delenv("NEEDKEY_KEY", raising=False)
        _register(
            name="needkey",
            base_url="http://localhost:9/v1",
            api_key_env="NEEDKEY_KEY",
            capabilities={"language"},
            default_models={"language": "m"},
            # requires_api_key defaults True
        )
        with pytest.raises(ValueError, match="API key not found"):
            AIFactory.create_language("needkey", "m")


class TestOmlxProfile:
    def test_omlx_no_auth_language_and_embedding(self, monkeypatch):
        for var in ("OMLX_API_KEY", "OMLX_API_BASE"):
            monkeypatch.delenv(var, raising=False)
        llm = AIFactory.create_language("omlx", "some-model")
        emb = AIFactory.create_embedding("omlx", "some-embed")
        assert llm.api_key == "not-required"
        assert emb.api_key == "not-required"
        assert emb.base_url == "http://localhost:11435/v1"
        assert emb.provider == "omlx"

    def test_omlx_audio_modalities_unsupported(self, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        with pytest.raises(ProviderCapabilityError):
            AIFactory.create_speech_to_text("omlx", "x")
        with pytest.raises(ProviderCapabilityError):
            AIFactory.create_text_to_speech("omlx", "x")

    def test_omlx_no_default_requires_model(self, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        with pytest.raises(ValueError, match="no default model"):
            AIFactory.create_embedding("omlx", None)

    def test_omlx_base_url_override(self, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        monkeypatch.setenv("OMLX_API_BASE", "http://localhost:9999/v1")
        model = AIFactory.create_language("omlx", "m")
        assert model.base_url == "http://localhost:9999/v1"


class TestHybridProvider:
    def test_xai_tts_falls_through_to_first_class(self, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", "test-key")
        model = AIFactory.create_text_to_speech("xai", "grok-tts")
        assert type(model).__name__ == "XAITextToSpeechModel"

    def test_xai_language_uses_profile(self, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", "test-key")
        model = AIFactory.create_language("xai", "grok-2-latest")
        assert type(model).__name__ == "OpenAICompatibleLanguageModel"


# =============================================================================
# Collision warning
# =============================================================================


class TestCollisionWarning:
    def test_declaring_capability_that_shadows_class_warns(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            AIFactory.register_openai_compatible_profile(
                OpenAICompatibleProfile(
                    name="xai",
                    base_url="http://x/v1",
                    api_key_env="XAI_API_KEY",
                    capabilities={"language", "text_to_speech"},
                    default_models={"language": "grok"},
                )
            )
        assert any("shadows" in str(x.message) for x in w)

    def test_language_only_profile_does_not_warn_for_tts_class(self):
        # xAI default (language-only) must NOT warn even though a TTS class exists.
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            AIFactory.register_openai_compatible_profile(
                OpenAICompatibleProfile(
                    name="xai2",
                    base_url="http://x/v1",
                    api_key_env="XAI_API_KEY",
                    capabilities={"language"},
                    default_models={"language": "grok"},
                )
            )
        assert not [x for x in w if "shadows" in str(x.message)]


class TestProfileEmbeddingBatchCeiling:
    @pytest.mark.parametrize("ceiling", [0, -1, "32", 3.5, True])
    def test_rejects_invalid_ceiling(self, ceiling):
        with pytest.raises(ValueError, match="max_embed_batch_size"):
            OpenAICompatibleProfile(
                name="multi",
                base_url="https://embedding.example/v1",
                api_key_env="MULTI_KEY",
                max_embed_batch_size=ceiling,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize(
        "ceiling, override, sizes",
        [
            (32, None, [32, 1]),
            (32, 16, [16, 16, 1]),
            (32, 64, [32, 1]),
            (None, None, [2048, 1]),
        ],
    )
    async def test_sends_ordered_batches(
        self, _env, asynchronous, ceiling, override, sizes
    ):
        kwargs = {"max_embed_batch_size": ceiling} if ceiling is not None else {}
        _register(
            name="multi",
            base_url="https://embedding.example/v1",
            api_key_env="MULTI_KEY",
            capabilities={"embedding"},
            default_models={"embedding": "e"},
            **kwargs,
        )
        config = {"embed_batch_size": override} if override is not None else {}
        model = AIFactory.create_embedding("multi", None, config=config)
        texts = [str(i) for i in range(sum(sizes))]
        batches = []

        def handle(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            assert "embed_batch_size" not in payload
            assert "max_embed_batch_size" not in payload
            batch = payload["input"]
            batches.append(batch)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": i, "embedding": [float(text)]}
                        for i, text in enumerate(batch)
                    ]
                },
            )

        transport = httpx.MockTransport(handle)
        with httpx.Client(transport=transport) as client:
            async with httpx.AsyncClient(transport=transport) as async_client:
                model.client, model.async_client = client, async_client
                result = await model.aembed(texts) if asynchronous else model.embed(texts)
        assert [len(batch) for batch in batches] == sizes
        assert [text for batch in batches for text in batch] == texts
        assert result == [[float(text)] for text in texts]


class TestSiliconFlowProfile:
    """The requests SiliconFlow receives, on both of its platforms."""

    @pytest.fixture(params=[None, "https://api.siliconflow.cn/v1"])
    def base_url(self, request, monkeypatch):
        monkeypatch.setenv("SILICONFLOW_API_KEY", "k")
        monkeypatch.delenv("SILICONFLOW_BASE_URL", raising=False)
        if request.param:
            monkeypatch.setenv("SILICONFLOW_BASE_URL", request.param)
        return request.param or "https://api.siliconflow.com/v1"

    @staticmethod
    async def _call(model, handle, method, *args, asynchronous):
        transport = httpx.MockTransport(handle)
        with httpx.Client(transport=transport) as client:
            async with httpx.AsyncClient(transport=transport) as async_client:
                model.client, model.async_client = client, async_client
                if asynchronous:
                    return await getattr(model, f"a{method}")(*args)
                return getattr(model, method)(*args)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("count, sizes", [(32, [32]), (33, [32, 1])])
    async def test_embedding_sends_at_most_32_texts(
        self, base_url, asynchronous, count, sizes
    ):
        texts = [str(i) for i in range(count)]
        batches = []

        def handle(request: httpx.Request) -> httpx.Response:
            assert str(request.url) == f"{base_url}/embeddings"
            payload = json.loads(request.content)
            assert payload["model"] == "BAAI/bge-m3"
            batches.append(payload["input"])
            data = [
                {"index": i, "embedding": [float(text)]}
                for i, text in enumerate(payload["input"])
            ]
            return httpx.Response(200, json={"data": data})

        model = AIFactory.create_embedding("siliconflow")
        result = await self._call(
            model, handle, "embed", texts, asynchronous=asynchronous
        )

        assert [len(batch) for batch in batches] == sizes
        assert [text for batch in batches for text in batch] == texts
        assert result == [[float(text)] for text in texts]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_transcription_request_and_text_only_response(
        self, base_url, asynchronous
    ):
        requests = []

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append((str(request.url), request.read()))
            return httpx.Response(200, json={"text": "hello"})

        audio = io.BytesIO(b"audio")
        audio.name = "speech.mp3"
        model = AIFactory.create_speech_to_text("siliconflow")
        result = await self._call(
            model, handle, "transcribe", audio, asynchronous=asynchronous
        )

        [(url, body)] = requests
        assert url == f"{base_url}/audio/transcriptions"
        assert b"FunAudioLLM/SenseVoiceSmall" in body
        assert b'filename="speech.mp3"' in body
        assert result.text == "hello"
        assert result.provider == "siliconflow"
        assert result.segments is None
        assert result.duration is None
