"""Offline tests for mapping local embedding batches back to their inputs."""

from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
transformers = pytest.importorskip("esperanto.providers.embedding.transformers")


@pytest.fixture
def model(monkeypatch):
    cls = transformers.TransformersEmbeddingModel
    with patch.object(cls, "_initialize_model"):
        instance = cls(
            model_name="local/test", device="cpu", config={"late_chunking": True}
        )
    instance._max_chunk_tokens = 10
    instance.tokenizer = lambda batch, **kwargs: {
        "values": torch.tensor([VECTORS[t] for t in batch])
    }
    instance.model = lambda values: values
    monkeypatch.setattr(instance, "_count_tokens", lambda text: len(text) // 4)
    monkeypatch.setattr(instance, "_pool_embeddings", lambda output, mask: output)
    return instance


TEXTS = ["a" * 100, "b" * 80, "c" * 40]
VECTORS = {
    "first": [3.0, 0.0, 0.0],
    "second": [0.0, 3.0, 0.0],
    "third": [0.0, 0.0, 3.0],
    TEXTS[0]: [4.0, 0.0, 0.0],
    TEXTS[1]: [0.0, 5.0, 0.0],
    TEXTS[2]: [0.0, 0.0, 6.0],
}


def test_late_chunking_loads_only_the_requested_model():
    # Patched where it is imported, so a load through this module is recorded.
    with (
        patch.object(transformers, "AutoTokenizer") as tokenizer,
        patch.object(transformers, "AutoModel") as auto_model,
        patch.object(transformers, "SentenceTransformer") as sentence_transformer,
    ):
        transformers.TransformersEmbeddingModel(
            model_name="local/test", device="cpu", config={"late_chunking": True}
        )
    for loader in (tokenizer, auto_model):
        calls = loader.from_pretrained.call_args_list
        assert [call.args for call in calls] == [("local/test",)]
    sentence_transformer.assert_not_called()


@pytest.mark.parametrize("packages_available", [True, False])
def test_late_chunking_groups_sentences_within_token_budget(
    model, monkeypatch, packages_available
):
    monkeypatch.setattr(
        transformers, "ADVANCED_FEATURES_AVAILABLE", packages_available
    )
    # The fixture allows 10 tokens per chunk, estimated as 4 characters each.
    first, second = "A" * 19 + ".", "B" * 19 + "!"
    too_long, last = "C" * 79 + "?", "D" * 19 + "."
    text = " ".join([first, second, too_long, last])

    chunks = model._apply_late_chunking([text, "Short. Text."])

    # The sentence of 20 tokens does not fit in a chunk, so it is cut in two.
    halves = [too_long[:40], too_long[40:]]
    assert chunks == [f"{first} {second}", *halves, last, "Short. Text."]


@pytest.mark.parametrize("packages_available", [True, False])
@pytest.mark.parametrize("length, expected_chunks", [(0, 1), (43, 1), (48, 2)])
def test_late_chunking_limit_is_in_tokens(
    model, monkeypatch, packages_available, length, expected_chunks
):
    monkeypatch.setattr(
        transformers, "ADVANCED_FEATURES_AVAILABLE", packages_available
    )
    # The fixture allows 10 tokens: 43 characters count as 10, two sentences of 24
    # and 23 characters count as 6 + 5.
    text = ("A" * 23 + ". " + "B" * 23)[:length]

    assert len(model._apply_late_chunking([text])) == expected_chunks


@pytest.mark.parametrize(
    "config, warns",
    [
        ({"late_chunking": True}, False),
        ({"task_type": "retrieval_query"}, False),
        ({"output_dimensions": None}, False),
        ({"output_dimensions": 0}, True),
        ({"output_dimensions": 256}, True),
    ],
)
def test_warns_only_when_missing_packages_change_the_result(
    monkeypatch, caplog, config, warns
):
    monkeypatch.setattr(transformers, "ADVANCED_FEATURES_AVAILABLE", False)
    cls = transformers.TransformersEmbeddingModel
    with patch.object(cls, "_initialize_model"):
        cls(model_name="local/test", device="cpu", config=config)
    assert ("dependencies not available" in caplog.text) is warns


@pytest.mark.parametrize("mode", ["enabled", "disabled"])
@pytest.mark.parametrize("use_async", [False, True])
async def test_preserves_mapping_across_batches(model, monkeypatch, mode, use_async):
    def split(text):
        return ["first", "second", "third"] if text == TEXTS[0] else [text]

    model.late_chunking = mode != "disabled"
    monkeypatch.setattr(model, "_semantic_chunk_text", split)
    embed = model.aembed if use_async else model.embed
    result = embed(TEXTS, batch_size=2)
    if use_async:
        result = await result
    expected = [VECTORS[text] for text in TEXTS]
    if model.late_chunking:
        expected[0] = [1.0, 1.0, 1.0]
    assert result == expected


async def embed_with(model, use_async, **options):
    if use_async:
        return await model.aembed(TEXTS, **options)
    return model.embed(TEXTS, **options)


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "config_value, call_value, chunked",
    [
        (False, True, True),
        (True, False, False),
        (True, None, True),
        (False, None, False),
    ],
)
async def test_late_chunking_in_call_wins_over_config(
    model, monkeypatch, config_value, call_value, chunked, use_async
):
    def split(text):
        return ["first", "second", "third"] if text == TEXTS[0] else [text]

    model.late_chunking = config_value
    monkeypatch.setattr(model, "_semantic_chunk_text", split)

    result = await embed_with(model, use_async, late_chunking=call_value)

    assert result[0] == ([1.0, 1.0, 1.0] if chunked else VECTORS[TEXTS[0]])
    assert result[1:] == [VECTORS[text] for text in TEXTS[1:]]
    assert model.late_chunking is config_value


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "config_value, call_value, truncated",
    [
        (False, True, True),
        (True, False, False),
        (True, None, True),
        (False, None, False),
    ],
)
async def test_truncation_in_call_wins_over_config(
    model, config_value, call_value, truncated, use_async
):
    tokenize, seen = model.tokenizer, []

    def record(batch, **kwargs):
        seen.append(kwargs["truncation"])
        return tokenize(batch, **kwargs)

    model.tokenizer = record
    model.late_chunking = False
    model.truncate_at_max_length = config_value

    await embed_with(model, use_async, truncate_at_max_length=call_value)

    assert seen == [truncated]
    assert model.truncate_at_max_length is config_value


@pytest.mark.parametrize("use_async", [False, True])
async def test_rejects_partial_batch_even_when_no_text_splits(
    model, monkeypatch, use_async
):
    monkeypatch.setattr(model, "_apply_late_chunking", lambda texts: texts)
    model.model = lambda values: values[:-1]
    with pytest.raises(RuntimeError, match="expected 2"):
        if use_async:
            await model.aembed(TEXTS, batch_size=2)
        else:
            model.embed(TEXTS, batch_size=2)


def test_rejects_empty_chunk_group(model, monkeypatch):
    monkeypatch.setattr(model, "_apply_late_chunking", lambda texts: [])
    with pytest.raises(RuntimeError, match="index 0"):
        model.embed(TEXTS)


@pytest.mark.parametrize("count", [1, 3])
def test_rejects_inconsistent_chunk_totals(model, count):
    with pytest.raises(RuntimeError, match="Invalid chunk mapping"):
        model._aggregate_chunked_embeddings([[1.0], [2.0]], [count])
