"""Regressions for the cleanup in #387 across the OpenAI-style providers."""

import logging
from unittest.mock import patch

import httpx
import pytest

from esperanto.providers.llm import openai as openai_module
from esperanto.providers.llm import openai_compatible as compatible_module
from esperanto.providers.llm.azure import AzureLanguageModel
from esperanto.providers.llm.groq import GroqLanguageModel
from esperanto.providers.llm.mistral import MistralLanguageModel
from esperanto.providers.llm.openai import OpenAILanguageModel
from esperanto.providers.llm.openai_compatible import OpenAICompatibleLanguageModel
from esperanto.providers.llm.openrouter import OpenRouterLanguageModel
from esperanto.providers.llm.perplexity import PerplexityLanguageModel
from esperanto.providers.llm.structured_output import resolve_structured_output

MESSAGES = [{"role": "user", "content": "Capital of France?"}]


@pytest.mark.parametrize("error", [TypeError, AttributeError])
@pytest.mark.parametrize(
    "build",
    [
        lambda: OpenAILanguageModel(model_name="gpt-4o", api_key="k"),
        lambda: AzureLanguageModel(
            model_name="gpt-4o",
            api_key="k",
            config={"azure_endpoint": "https://r.example", "api_version": "2024-10-21"},
        ),
        lambda: GroqLanguageModel(model_name="m", api_key="k"),
        lambda: OpenRouterLanguageModel(model_name="m", api_key="k"),
        lambda: PerplexityLanguageModel(model_name="sonar", api_key="k"),
        lambda: OpenAICompatibleLanguageModel(
            model_name="m", api_key="k", base_url="https://r.example/v1"
        ),
    ],
    ids=["openai", "azure", "groq", "openrouter", "perplexity", "openai-compatible"],
)
def test_to_langchain_does_not_hide_client_errors(build, error):
    """Falling back to LangChain's clients would drop timeout and SSL (D-021)."""
    model = build()
    with patch.object(model, "_create_langchain_http_clients", side_effect=error("boom")):
        with pytest.raises(error, match="boom"):
            model.to_langchain()


@pytest.mark.parametrize("method", ["chat_complete", "achat_complete"])
@pytest.mark.parametrize("rejects_json_object", [False, True])
async def test_openai_compatible_resolves_structured_output_once(
    method, rejects_json_object
):
    """One resolution per call, including the retry without response_format."""
    requests = []

    def handler(request):
        requests.append(request)
        if rejects_json_object and len(requests) == 1:
            message = compatible_module._JSON_OBJECT_RESPONSE_FORMAT_ERROR
            return httpx.Response(400, json={"error": {"message": message}})
        return httpx.Response(
            200,
            json={
                "id": "1",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"city": "Paris"}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    model = OpenAICompatibleLanguageModel(
        model_name="m",
        api_key="k",
        base_url="https://r.example/v1",
        structured={"type": "json_object"},
    )
    model.client = httpx.Client(transport=httpx.MockTransport(handler))
    model.async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with patch.object(
        compatible_module, "resolve_structured_output", wraps=resolve_structured_output
    ) as child, patch.object(
        openai_module, "resolve_structured_output", wraps=resolve_structured_output
    ) as parent:
        result = getattr(model, method)(MESSAGES)
        if method.startswith("a"):
            result = await result

    assert child.call_count + parent.call_count == 1
    assert result.content == '{"city": "Paris"}'
    assert b"response_format" in requests[0].content
    assert len(requests) == (2 if rejects_json_object else 1)
    if rejects_json_object:
        assert b"response_format" not in requests[1].content


def test_mistral_model_listing_failure_is_logged_not_printed(caplog, capsys):
    model = MistralLanguageModel(api_key="k")
    model.client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(500, json={"error": {"message": "down"}})
        )
    )
    # setup_logging() may have attached a stdout handler to the "esperanto" logger.
    with caplog.at_level(logging.WARNING), patch.object(
        logging.getLogger("esperanto"), "handlers", []
    ):
        models = model._get_models()
    assert models
    assert "Mistral API error: down" in caplog.text
    assert capsys.readouterr().out == ""
