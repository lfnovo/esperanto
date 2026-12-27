"""Real integration tests for chat completion - these call actual APIs.

These tests verify that basic chat completion (sync/async, streaming/non-streaming)
works correctly with real API calls across all LLM providers.

Run with: uv run pytest tests/integration/test_chat_completion_real.py -v -s
"""

import os

import pytest

from esperanto import AIFactory
from esperanto.common_types import ChatCompletion, ChatCompletionChunk


def _ollama_available(required_model: str = "") -> bool:
    """Probe for a reachable Ollama instance, optionally requiring a model.

    Ollama defaults to ``http://localhost:11434`` per its own provider source,
    so the test should run whenever Ollama is reachable — locally OR via the
    optional ``OLLAMA_BASE_URL`` / ``OLLAMA_API_BASE`` env override. Avoids
    skipping tests when the user has Ollama running locally without setting
    an env var.

    When ``required_model`` is supplied, also confirm that model is in the
    server's ``/api/tags`` listing — protects tests that need a specific
    model (e.g. tool-calling needs ``qwen3:32b``) from running and failing
    against a server that doesn't have it pulled.
    """
    import httpx
    base_url = (
        os.getenv("OLLAMA_BASE_URL")
        or os.getenv("OLLAMA_API_BASE")
        or "http://localhost:11434"
    )
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=2.0)
        if response.status_code != 200:
            return False
        if required_model:
            tags = [m.get("name", "") for m in response.json().get("models", [])]
            return any(required_model in tag for tag in tags)
        return True
    except Exception:
        return False


MESSAGES = [{"role": "user", "content": "Say hello in one sentence."}]


# =============================================================================
# OpenAI Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not configured",
)
class TestOpenAIChat:
    """Real integration tests for OpenAI chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("openai", "gpt-5.4-mini")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("openai", "gpt-5.4-mini")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("openai", "gpt-5.4-mini")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("openai", "gpt-5.4-mini")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Anthropic Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not configured",
)
class TestAnthropicChat:
    """Real integration tests for Anthropic chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("anthropic", "claude-haiku-4-5-20251001")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("anthropic", "claude-haiku-4-5-20251001")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("anthropic", "claude-haiku-4-5-20251001")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("anthropic", "claude-haiku-4-5-20251001")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Google Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="GOOGLE_API_KEY or GEMINI_API_KEY not configured",
)
class TestGoogleChat:
    """Real integration tests for Google chat completion."""

    def test_sync_chat_complete(self):
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        model = AIFactory.create_language("google", "gemini-3.5-flash-lite", config={"api_key": api_key})
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        model = AIFactory.create_language("google", "gemini-3.5-flash-lite", config={"api_key": api_key})
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        model = AIFactory.create_language("google", "gemini-3.5-flash-lite", config={"api_key": api_key})
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        model = AIFactory.create_language("google", "gemini-3.5-flash-lite", config={"api_key": api_key})
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Vertex AI Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (os.getenv("VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")),
    reason="Vertex AI requires VERTEX_PROJECT or GOOGLE_CLOUD_PROJECT (auth via ADC, GOOGLE_APPLICATION_CREDENTIALS, or gcloud)",
)
class TestVertexChat:
    """Real integration tests for Vertex AI chat completion.

    NOTE: Vertex AI requires a project ID via env var. Authentication is
    auto-discovered by the Google SDK (ADC, GOOGLE_APPLICATION_CREDENTIALS,
    or gcloud login).
    """

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("vertex", "gemini-3.8-flash")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("vertex", "gemini-3.8-flash")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("vertex", "gemini-3.8-flash")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("vertex", "gemini-3.8-flash")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Azure Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not (
        (os.getenv("AZURE_OPENAI_API_KEY_LLM") or os.getenv("AZURE_OPENAI_API_KEY"))
        and (os.getenv("AZURE_OPENAI_ENDPOINT_LLM") or os.getenv("AZURE_OPENAI_ENDPOINT"))
        and (
            os.getenv("AZURE_OPENAI_API_VERSION_LLM")
            or os.getenv("OPENAI_API_VERSION")
            or os.getenv("AZURE_OPENAI_API_VERSION")
        )
    ),
    reason="Azure LLM requires API key, endpoint, and API version (AZURE_OPENAI_API_KEY[_LLM] + AZURE_OPENAI_ENDPOINT[_LLM] + AZURE_OPENAI_API_VERSION[_LLM])",
)
class TestAzureChat:
    """Real integration tests for Azure OpenAI chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_LLM", "gpt-4o-mini"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_LLM") or os.getenv("AZURE_OPENAI_API_KEY"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_LLM") or os.getenv("AZURE_OPENAI_ENDPOINT"),
                "api_version": (
                    os.getenv("AZURE_OPENAI_API_VERSION_LLM")
                    or os.getenv("OPENAI_API_VERSION")
                    or os.getenv("AZURE_OPENAI_API_VERSION")
                    or "2024-12-01-preview"
                ),
            },
        )
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_LLM", "gpt-4o-mini"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_LLM") or os.getenv("AZURE_OPENAI_API_KEY"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_LLM") or os.getenv("AZURE_OPENAI_ENDPOINT"),
                "api_version": (
                    os.getenv("AZURE_OPENAI_API_VERSION_LLM")
                    or os.getenv("OPENAI_API_VERSION")
                    or os.getenv("AZURE_OPENAI_API_VERSION")
                    or "2024-12-01-preview"
                ),
            },
        )
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_LLM", "gpt-4o-mini"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_LLM") or os.getenv("AZURE_OPENAI_API_KEY"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_LLM") or os.getenv("AZURE_OPENAI_ENDPOINT"),
                "api_version": (
                    os.getenv("AZURE_OPENAI_API_VERSION_LLM")
                    or os.getenv("OPENAI_API_VERSION")
                    or os.getenv("AZURE_OPENAI_API_VERSION")
                    or "2024-12-01-preview"
                ),
            },
        )
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language(
            "azure",
            os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME_LLM", "gpt-4o-mini"),
            config={
                "api_key": os.getenv("AZURE_OPENAI_API_KEY_LLM") or os.getenv("AZURE_OPENAI_API_KEY"),
                "base_url": os.getenv("AZURE_OPENAI_ENDPOINT_LLM") or os.getenv("AZURE_OPENAI_ENDPOINT"),
                "api_version": (
                    os.getenv("AZURE_OPENAI_API_VERSION_LLM")
                    or os.getenv("OPENAI_API_VERSION")
                    or os.getenv("AZURE_OPENAI_API_VERSION")
                    or "2024-12-01-preview"
                ),
            },
        )
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Mistral Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("MISTRAL_API_KEY"),
    reason="MISTRAL_API_KEY not configured",
)
class TestMistralChat:
    """Real integration tests for Mistral chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("mistral", "mistral-small-latest")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("mistral", "mistral-small-latest")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("mistral", "mistral-small-latest")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("mistral", "mistral-small-latest")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Ollama Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not _ollama_available(),
    reason="Ollama not reachable at configured base URL or localhost:11434",
)
class TestOllamaChat:
    """Real integration tests for Ollama chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language(
            "ollama", "qwen3:32b", config={"base_url": os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_API_BASE")}
        )
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language(
            "ollama", "qwen3:32b", config={"base_url": os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_API_BASE")}
        )
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language(
            "ollama", "qwen3:32b", config={"base_url": os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_API_BASE")}
        )
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language(
            "ollama", "qwen3:32b", config={"base_url": os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_API_BASE")}
        )
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Groq Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY not configured",
)
class TestGroqChat:
    """Real integration tests for Groq chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("groq", "openai/gpt-oss-120b")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("groq", "openai/gpt-oss-120b")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("groq", "openai/gpt-oss-120b")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("groq", "openai/gpt-oss-120b")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# OpenRouter Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not configured",
)
class TestOpenRouterChat:
    """Real integration tests for OpenRouter chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("openrouter", "openai/gpt-4o-mini")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("openrouter", "openai/gpt-4o-mini")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("openrouter", "openai/gpt-4o-mini")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("openrouter", "openai/gpt-4o-mini")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Perplexity Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("PERPLEXITY_API_KEY"),
    reason="PERPLEXITY_API_KEY not configured",
)
class TestPerplexityChat:
    """Real integration tests for Perplexity chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("perplexity", "sonar")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("perplexity", "sonar")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("perplexity", "sonar")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("perplexity", "sonar")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# DeepSeek Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("DEEPSEEK_API_KEY"),
    reason="DEEPSEEK_API_KEY not configured",
)
class TestDeepSeekChat:
    """Real integration tests for DeepSeek chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("deepseek", "deepseek-chat")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("deepseek", "deepseek-chat")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("deepseek", "deepseek-chat")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("deepseek", "deepseek-chat")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# xAI Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("XAI_API_KEY"),
    reason="XAI_API_KEY not configured",
)
class TestXAIChat:
    """Real integration tests for xAI chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("xai", "grok-3")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("xai", "grok-3")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("xai", "grok-3")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("xai", "grok-3")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# DashScope Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("DASHSCOPE_API_KEY"),
    reason="DASHSCOPE_API_KEY not configured",
)
class TestDashScopeChat:
    """Real integration tests for DashScope chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("dashscope", "qwen-plus")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("dashscope", "qwen-plus")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("dashscope", "qwen-plus")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("dashscope", "qwen-plus")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# SiliconFlow Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("SILICONFLOW_API_KEY"),
    reason="SILICONFLOW_API_KEY not configured",
)
class TestSiliconFlowChat:
    """Real integration tests for SiliconFlow chat and model discovery."""

    MODEL = "deepseek-ai/DeepSeek-V3.1-Terminus"

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("siliconflow", self.MODEL)
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("siliconflow", self.MODEL)
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content

    def test_sync_streaming(self):
        model = AIFactory.create_language("siliconflow", self.MODEL)
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert total_content

    async def test_async_streaming(self):
        model = AIFactory.create_language("siliconflow", self.MODEL)
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert total_content

    def test_model_discovery(self):
        models = AIFactory.get_provider_models("siliconflow")
        assert models
        assert any(model.id == self.MODEL for model in models)


# =============================================================================
# MiniMax Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("MINIMAX_API_KEY"),
    reason="MINIMAX_API_KEY not configured",
)
class TestMiniMaxChat:
    """Real integration tests for MiniMax chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("minimax", "MiniMax-M3")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("minimax", "MiniMax-M3")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("minimax", "MiniMax-M3")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("minimax", "MiniMax-M3")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Z.ai Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("ZAI_API_KEY"),
    reason="ZAI_API_KEY not configured",
)
class TestZaiChat:
    """Real integration tests for Z.ai chat completion."""

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("zai", "glm-5.2")
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("zai", "glm-5.2")
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_sync_streaming(self):
        model = AIFactory.create_language("zai", "glm-5.2")
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0

    async def test_async_streaming(self):
        model = AIFactory.create_language("zai", "glm-5.2")
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert len(total_content) > 0


# =============================================================================
# Eden AI Tests
# =============================================================================


@pytest.mark.release
@pytest.mark.release_skipif(
    lambda: not os.getenv("EDENAI_API_KEY"),
    reason="EDENAI_API_KEY not configured",
)
class TestEdenAIChat:
    """Real integration tests for Eden AI chat and model discovery."""

    MODEL = "gpt-5.5"
    EMBEDDING_MODEL = "mistral-embed"

    def test_sync_chat_complete(self):
        model = AIFactory.create_language("edenai", self.MODEL)
        response = model.chat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content

    async def test_async_chat_complete(self):
        model = AIFactory.create_language("edenai", self.MODEL)
        response = await model.achat_complete(messages=MESSAGES)
        assert isinstance(response, ChatCompletion)
        assert response.choices[0].message.content

    def test_sync_streaming(self):
        model = AIFactory.create_language("edenai", self.MODEL)
        response = model.chat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert total_content

    async def test_async_streaming(self):
        model = AIFactory.create_language("edenai", self.MODEL)
        response = await model.achat_complete(messages=MESSAGES, stream=True)
        total_content = ""
        async for chunk in response:
            assert isinstance(chunk, ChatCompletionChunk)
            if chunk.choices[0].delta.content:
                total_content += chunk.choices[0].delta.content
        assert total_content

    def test_language_discovery_excludes_embeddings(self):
        """/v3/models carries the chat catalog and no embedding ids."""
        models = AIFactory.get_provider_models("edenai", model_type="language")
        ids = {model.id for model in models}
        assert self.MODEL in ids
        assert self.EMBEDDING_MODEL not in ids
        assert all(model.type == "language" for model in models)

    def test_embedding_discovery_uses_the_embeddings_listing(self):
        """The default embedding model comes from /v3/embeddings/models."""
        models = AIFactory.get_provider_models("edenai", model_type="embedding")
        ids = {model.id for model in models}
        assert self.EMBEDDING_MODEL in ids
        assert all(model.type == "embedding" for model in models)

    def test_discovery_without_filter_returns_both_modalities(self):
        models = AIFactory.get_provider_models("edenai")
        types = {model.type for model in models}
        assert types == {"language", "embedding"}

    def test_eu_embedding_discovery(self):
        """An explicit EU base_url reaches discovery and lists embeddings."""
        eu_models = AIFactory.get_provider_models(
            "edenai",
            model_type="embedding",
            base_url="https://api.eu.edenai.run/v3",
        )
        assert eu_models
        assert all(model.type == "embedding" for model in eu_models)
        assert self.EMBEDDING_MODEL in {model.id for model in eu_models}
