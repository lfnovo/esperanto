"""Check that options a provider does not support are reported, not dropped in silence."""

import json
import warnings
from typing import ClassVar, Mapping

import httpx
import pytest

from esperanto import AIFactory
from esperanto.providers.embedding.base import EmbeddingModel

OPTIONS = ["late_chunking", "truncate_at_max_length"]
SETTINGS: Mapping[str, dict] = {
    "openai": {},
    "azure": {
        "azure_endpoint": "https://test.openai.azure.com",
        "api_version": "2024-12-01-preview",
    },
    "openrouter": {},
    "openai-compatible": {"base_url": "http://localhost:1234/v1"},
    "edenai": {},
    "ppq": {},
    "omlx": {},
    "mistral": {},
    "ollama": {},
    "voyage": {},
    "cohere": {},
    "google": {},
    "vertex": {},
}


def respond(request):
    """Answer any provider's request with one vector per text."""
    body = json.loads(request.content)
    texts = next(
        body[key] for key in ("input", "texts", "requests", "instances") if key in body
    )
    vectors = [[0.1, 0.2] for _ in texts]
    if request.url.path.endswith("/v2/embed"):  # Cohere
        embeddings = {"float": vectors}
    elif request.url.path.endswith("/api/embed"):  # Ollama
        embeddings = vectors
    else:  # Google
        embeddings = [{"values": vector} for vector in vectors]
    return httpx.Response(
        200,
        json={
            "data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)],
            "embeddings": embeddings,
            "predictions": [{"embeddings": {"values": v}} for v in vectors],
        },
    )


@pytest.fixture(autouse=True)
def vertex_credentials(monkeypatch):
    """Use a test project and do not look up real Google Cloud credentials."""
    monkeypatch.setenv("VERTEX_PROJECT", "test-project")
    target = "esperanto.providers.embedding.vertex.VertexEmbeddingModel"
    monkeypatch.setattr(f"{target}._load_credentials", lambda self: None)
    monkeypatch.setattr(f"{target}._get_access_token", lambda self: "token")


async def embed(provider, config, use_async, texts=("hello",), **kwargs):
    """Embed through a mock transport; return the bodies sent and the warnings."""
    options = {**config, **SETTINGS.get(provider, {})}
    if provider not in ("vertex", "ollama"):
        options["api_key"] = "test-key"
    model = AIFactory.create_embedding(provider, "test-model", config=options)
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return respond(request)

    transport = httpx.MockTransport(handler)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if use_async:
            async with httpx.AsyncClient(transport=transport) as client:
                model.async_client = client
                result = await model.aembed(list(texts), **kwargs)
        else:
            with httpx.Client(transport=transport) as client:
                model.client = client
                result = model.embed(list(texts), **kwargs)
    assert len(result) == len(texts)
    return bodies, [w for w in caught if "does not support" in str(w.message)]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("provider", SETTINGS)
async def test_option_in_config_warns_and_is_not_sent(provider, option, use_async):
    bodies, caught = await embed(provider, {option: True}, use_async)
    plain_bodies, _ = await embed(provider, {}, use_async)

    (warning,) = caught
    assert warning.category is UserWarning
    assert repr(provider) in str(warning.message)
    assert repr(option) in str(warning.message)
    assert "3.0 will raise an error" in str(warning.message)
    assert warning.filename == __file__  # points at the caller of embed/aembed
    assert bodies == plain_bodies


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("provider", SETTINGS)
async def test_option_in_call_warns(provider, option, use_async):
    _, caught = await embed(provider, {}, use_async, **{option: True})

    (warning,) = caught
    assert repr(provider) in str(warning.message)
    assert repr(option) in str(warning.message)


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("value", [False, None])
@pytest.mark.parametrize("provider", SETTINGS)
async def test_option_turned_off_is_silent(provider, value, use_async):
    options = dict.fromkeys(OPTIONS, value)

    assert (await embed(provider, options, use_async))[1] == []
    assert (await embed(provider, {}, use_async, **options))[1] == []


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(("call_value", "expected"), [(False, 0), (None, 1)])
async def test_call_wins_over_config(call_value, expected, use_async):
    _, caught = await embed(
        "google", {"late_chunking": True}, use_async, late_chunking=call_value
    )
    assert len(caught) == expected


@pytest.mark.parametrize("use_async", [False, True])
async def test_warns_once_per_call_not_per_batch(use_async):
    bodies, caught = await embed(
        "openai",
        {"late_chunking": True, "embed_batch_size": 1},
        use_async,
        texts=("a", "b", "c"),
    )
    assert len(bodies) == 3
    assert len(caught) == 1


@pytest.mark.parametrize("use_async", [False, True])
async def test_supported_options_are_silent(use_async):
    bodies, caught = await embed("jina", dict.fromkeys(OPTIONS, True), use_async)
    assert caught == []
    assert bodies[0]["late_chunking"] is True
    assert bodies[0]["truncate"] is True


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("option", "field"), [("late_chunking", "late_chunking"), ("truncate_at_max_length", "truncate")]
)
@pytest.mark.parametrize(
    ("config_value", "call_value", "sent"),
    [
        (False, True, True),
        (True, False, False),
        (True, None, True),
        (False, None, False),
    ],
)
async def test_supported_option_in_call_wins_over_config(
    option, field, config_value, call_value, sent, use_async
):
    bodies, caught = await embed(
        "jina",
        {option: config_value, "embed_batch_size": 1},
        use_async,
        texts=("a", "b"),
        **{option: call_value},
    )
    assert caught == []
    assert [body.get(field, False) for body in bodies] == [sent, sent]


class NewProvider(EmbeddingModel):
    """A provider that only declares what it supports and uses the shared loop."""

    SUPPORTED_FEATURES: ClassVar[list[str]] = ["late_chunking"]

    def embed(self, texts, **kwargs):
        return [[0.0] for batch in self._iter_embed_batches(texts) for _ in batch]

    async def aembed(self, texts, **kwargs):
        return self.embed(texts, **kwargs)

    @property
    def provider(self):
        return "new-provider"

    def _get_models(self):
        return []

    def _get_default_model(self):
        return "model"


def test_new_provider_needs_only_supported_features():
    model = NewProvider(config=dict.fromkeys(OPTIONS, True))

    with pytest.warns(UserWarning, match="'new-provider'") as caught:
        model.embed(["hello"])

    (warning,) = caught
    assert "'truncate_at_max_length'" in str(warning.message)
