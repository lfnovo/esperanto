"""Check that task_type and output_dimensions reach each provider's request body."""

import json

import httpx
import pytest

from esperanto import AIFactory
from esperanto.common_types.task_type import EmbeddingTaskType

VECTOR = [0.1, 0.2]
RESPONSE = {
    "data": [{"index": 0, "embedding": VECTOR}],  # OpenAI format, Voyage, Mistral
    "embeddings": [VECTOR],  # Ollama
    "predictions": [{"embeddings": {"values": VECTOR}}],  # Vertex
}
RESPONSES = {
    "cohere": {"embeddings": {"float": [VECTOR]}},
    "google": {"embeddings": [{"values": VECTOR}]},
}
ALL_PROVIDERS = [
    "openai",
    "azure",
    "openrouter",
    "openai-compatible",
    "ollama",
    "voyage",
    "mistral",
    "cohere",
    "google",
    "vertex",
    "jina",
]


@pytest.fixture(autouse=True)
def vertex_credentials(monkeypatch):
    """Use a test project and do not look up real Google Cloud credentials."""
    monkeypatch.setenv("VERTEX_PROJECT", "test-project")
    target = "esperanto.providers.embedding.vertex.VertexEmbeddingModel"
    monkeypatch.setattr(f"{target}._load_credentials", lambda self: None)
    monkeypatch.setattr(f"{target}._get_access_token", lambda self: "token")


def create_model(provider, config):
    settings = {
        "azure": {
            "azure_endpoint": "https://test.openai.azure.com",
            "api_version": "2024-12-01-preview",
        },
        "openai-compatible": {"base_url": "http://localhost:1234/v1"},
    }
    options = {**config, **settings.get(provider, {})}
    if provider not in ("vertex", "ollama"):
        options["api_key"] = "test-key"
    return AIFactory.create_embedding(provider, "test-model", config=options)


async def capture_body(provider, config, use_async=False, **kwargs):
    """Embed one text and return the JSON body that was sent."""
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=RESPONSES.get(provider, RESPONSE))

    model = create_model(provider, config)
    transport = httpx.MockTransport(handler)
    if use_async:
        async with httpx.AsyncClient(transport=transport) as client:
            model.async_client = client
            result = await model.aembed(["hello"], **kwargs)
    else:
        with httpx.Client(transport=transport) as client:
            model.client = client
            result = model.embed(["hello"], **kwargs)

    assert result == [VECTOR]
    (body,) = bodies
    return body


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("provider", "field"),
    [
        ("openai", "dimensions"),
        ("azure", "dimensions"),
        ("openrouter", "dimensions"),
        ("openai-compatible", "dimensions"),
        ("ollama", "dimensions"),
        ("voyage", "output_dimension"),
        ("mistral", "output_dimension"),
        ("cohere", "output_dimension"),
    ],
)
async def test_output_dimensions(provider, field, use_async):
    body = await capture_body(provider, {"output_dimensions": 256}, use_async)

    assert body[field] == 256
    assert "output_dimensions" not in body


@pytest.mark.parametrize("use_async", [False, True])
async def test_google_output_dimensions(use_async):
    body = await capture_body("google", {"output_dimensions": 256}, use_async)

    assert body["requests"][0]["output_dimensionality"] == 256


@pytest.mark.parametrize("use_async", [False, True])
async def test_vertex_task_type_and_output_dimensions(use_async):
    body = await capture_body(
        "vertex",
        {"task_type": "retrieval.query", "output_dimensions": 256},
        use_async,
    )

    assert body == {
        "instances": [{"content": "hello", "task_type": "RETRIEVAL_QUERY"}],
        "parameters": {"outputDimensionality": 256},
    }


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("provider", "task_type", "input_type"),
    [
        ("voyage", "retrieval.query", "query"),
        ("voyage", "retrieval.document", "document"),
        ("cohere", "retrieval.query", "search_query"),
        ("cohere", "retrieval.document", "search_document"),
        ("cohere", "classification", "classification"),
        ("cohere", "clustering", "clustering"),
        # Cohere requires an input_type, so other tasks use the default
        ("cohere", "similarity", "search_document"),
    ],
)
async def test_task_type_as_input_type(provider, task_type, input_type, use_async):
    body = await capture_body(provider, {"task_type": task_type}, use_async)

    assert body["input_type"] == input_type
    assert "task_type" not in body


async def test_voyage_leaves_out_unmapped_task_type():
    body = await capture_body("voyage", {"task_type": "clustering"})

    assert "input_type" not in body
    assert "task_type" not in body


@pytest.mark.parametrize(
    ("provider", "explicit"), [("cohere", "search_document"), ("voyage", "document")]
)
async def test_explicit_input_type_wins(provider, explicit):
    task = {"task_type": EmbeddingTaskType.RETRIEVAL_QUERY}

    body = await capture_body(provider, {**task, "input_type": explicit})
    assert body["input_type"] == explicit

    body = await capture_body(provider, task, input_type=explicit)
    assert body["input_type"] == explicit


@pytest.mark.parametrize("input_type", ["query", ""])
async def test_cohere_invalid_input_type(input_type):
    error = f"Invalid input_type '{input_type}'.*search_query"

    with pytest.raises(ValueError, match=error):
        create_model("cohere", {"input_type": input_type})

    with pytest.raises(ValueError, match=error):
        create_model("cohere", {}).embed(["hello"], input_type=input_type)


async def test_zero_output_dimensions_is_not_dropped():
    """The API decides whether the value is valid."""
    config = {"output_dimensions": 0}

    assert (await capture_body("openai", config))["dimensions"] == 0
    assert (await capture_body("cohere", config))["output_dimension"] == 0
    body = await capture_body("google", config)
    assert body["requests"][0]["output_dimensionality"] == 0
    body = await capture_body("vertex", config)
    assert body["parameters"] == {"outputDimensionality": 0}


async def test_native_dimensions_win():
    config = {"output_dimensions": 256, "dimensions": 128}
    body = await capture_body("openai", config)
    assert body["dimensions"] == 128

    body = await capture_body("openai", {"output_dimensions": 256}, dimensions=64)
    assert body["dimensions"] == 64


@pytest.mark.parametrize("provider", ALL_PROVIDERS)
def test_invalid_task_type(provider):
    with pytest.raises(ValueError, match="Invalid task_type 'retrieval.qurey'") as e:
        create_model(provider, {"task_type": "retrieval.qurey"})

    assert "'retrieval.query'" in str(e.value)


@pytest.mark.parametrize("task_type", ["", 5, ["retrieval.query"]])
def test_task_type_that_is_not_a_task(task_type):
    with pytest.raises(ValueError, match="Invalid task_type"):
        create_model("openai", {"task_type": task_type})


@pytest.mark.parametrize(
    ("task_type", "expected"),
    [
        ("retrieval_query", EmbeddingTaskType.RETRIEVAL_QUERY),
        ("question_answering", EmbeddingTaskType.QUESTION_ANSWERING),
    ],
)
def test_task_type_with_underscores(task_type, expected):
    model = create_model("openai", {"task_type": task_type})

    assert model.task_type is expected


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("openai", {"input": ["hello"], "model": "test-model"}),
        ("azure", {"input": ["hello"], "model": "test-model"}),
        ("openrouter", {"input": ["hello"], "model": "test-model"}),
        (
            "openai-compatible",
            {"input": ["hello"], "model": "test-model", "encoding_format": "float"},
        ),
        ("ollama", {"input": ["hello"], "model": "test-model"}),
        ("voyage", {"input": ["hello"], "model": "test-model"}),
        ("mistral", {"input": ["hello"], "model": "test-model"}),
        (
            "cohere",
            {
                "texts": ["hello"],
                "model": "test-model",
                "input_type": "search_document",
                "embedding_types": ["float"],
            },
        ),
        (
            "google",
            {
                "requests": [
                    {
                        "model": "models/test-model",
                        "content": {"parts": [{"text": "hello"}]},
                    }
                ]
            },
        ),
        ("vertex", {"instances": [{"content": "hello"}]}),
    ],
)
async def test_request_unchanged_without_settings(provider, expected):
    assert await capture_body(provider, {}) == expected
