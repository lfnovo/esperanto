"""Regression tests for to_langchain() streaming propagation (#555)."""

import sys
import types
from unittest.mock import patch

import pytest

from esperanto.providers.llm.anthropic import AnthropicLanguageModel
from esperanto.providers.llm.cohere import CohereLanguageModel
from esperanto.providers.llm.google import GoogleLanguageModel
from esperanto.providers.llm.mistral import MistralLanguageModel
from esperanto.providers.llm.vertex import VertexLanguageModel


def _make_stub_module(class_name: str, captured: list[dict]):
    mod = types.ModuleType("stub")

    class _StubChat:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    setattr(mod, class_name, _StubChat)
    return mod


def _build_model(provider: str, config: dict):
    if provider == "anthropic":
        return AnthropicLanguageModel(
            api_key="test-key", model_name="claude-3-5-sonnet-20241022", config=config
        )
    if provider == "google":
        return GoogleLanguageModel(
            api_key="test-key", model_name="gemini-2.0-flash", config=config
        )
    if provider == "vertex":
        return VertexLanguageModel(
            model_name="gemini-2.0-flash",
            config={"vertex_project": "test-proj", **config},
        )
    if provider == "mistral":
        return MistralLanguageModel(
            api_key="test-key", model_name="mistral-small-latest", config=config
        )
    if provider == "cohere":
        return CohereLanguageModel(
            api_key="test-key", model_name="command-r", config=config
        )
    raise AssertionError(provider)


ADAPTERS = [
    ("anthropic", "langchain_anthropic", "ChatAnthropic"),
    ("google", "langchain_google_genai", "ChatGoogleGenerativeAI"),
    ("vertex", "langchain_google_genai", "ChatGoogleGenerativeAI"),
    ("mistral", "langchain_mistralai", "ChatMistralAI"),
    ("cohere", "langchain_cohere", "ChatCohere"),
]


@pytest.mark.parametrize("provider,module_name,class_name", ADAPTERS)
@pytest.mark.parametrize(
    "config,expected",
    [
        ({}, None),
        ({"streaming": False}, None),
        ({"streaming": None}, None),
        ({"streaming": True}, True),
    ],
)
def test_to_langchain_forwards_streaming_only_when_true(
    provider, module_name, class_name, config, expected
):
    captured: list[dict] = []
    stub_modules = {
        module_name: _make_stub_module(class_name, captured),
        "langchain_core": types.ModuleType("langchain_core"),
        "langchain_core.language_models": types.ModuleType(
            "langchain_core.language_models"
        ),
        "langchain_core.language_models.chat_models": types.SimpleNamespace(
            BaseChatModel=object
        ),
    }
    with patch.dict(sys.modules, stub_modules):
        model = _build_model(provider, config)
        model.to_langchain()

    assert len(captured) == 1
    if expected is True:
        assert captured[0]["streaming"] is True
    else:
        assert "streaming" not in captured[0]
