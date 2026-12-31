"""Offline tests for the token limit, on small models with random weights."""

from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
hf = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("esperanto.providers.embedding.transformers")

E5 = "intfloat/multilingual-e5-large-instruct"
SIZES = {
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_attention_heads": 1,
    "intermediate_size": 8,
}


def build(
    model_name=E5, config_class=hf.XLMRobertaConfig, positions=514, declared=512, **kwargs
):
    """Create the provider with a real tokenizer and model that read `positions`."""
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "word": 4, "end": 5}
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    options = {} if declared is None else {"model_max_length": declared}
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_input_names=["input_ids", "attention_mask"],
        **options,
    )
    config = config_class(
        vocab_size=len(vocab), pad_token_id=1, max_position_embeddings=positions, **SIZES
    )
    torch.manual_seed(0)
    network = hf.AutoModel.from_config(config)
    with (
        patch.object(
            transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer
        ),
        patch.object(transformers.AutoModel, "from_pretrained", return_value=network),
    ):
        return transformers.TransformersEmbeddingModel(
            model_name=model_name, device="cpu", **kwargs
        )


# `<s>` and `</s>` count too, so 510 words fill the 512 tokens.
@pytest.mark.parametrize("words", [1, 510, 511, 1022, 3000])
@pytest.mark.parametrize("use_async", [False, True])
async def test_e5_embeds_texts_of_any_length(words, use_async):
    model = build()
    text = " ".join(["word"] * words)

    result = await model.aembed([text]) if use_async else model.embed([text])

    assert result == model.embed([" ".join(["word"] * min(words, 510))])


def test_one_long_text_does_not_fail_the_others():
    model = build()

    alone = model.embed(["word end"])
    together = model.embed(["word end", "word " * 700])

    assert len(together) == 2
    assert together[0] == pytest.approx(alone[0], abs=1e-5)


def test_late_chunking_splits_e5_texts_at_the_declared_limit():
    model = build(config={"late_chunking": True})
    text = " ".join(["Word " + "word " * 98 + "end."] * 8)

    assert len(model._apply_late_chunking([text])) == 2
    assert len(model.embed([text, "word"])) == 2


@pytest.mark.parametrize(
    "model_name, declared, expected",
    [
        (E5, 512, 512),
        ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", 512, 512),
        ("local/test", 256, 256),
        # A higher declared limit does not raise ours.
        ("Qwen/Qwen3-Embedding-4B", 131072, 8192),
        ("local/test", 8192, 512),
        # Tokenizers that declare no limit keep the one from the name.
        ("intfloat/e5-mistral-7b-instruct", None, 1024),
        ("local/test", None, 512),
    ],
)
def test_limit_is_the_lower_of_name_and_tokenizer(model_name, declared, expected):
    assert build(model_name, declared=declared)._max_chunk_tokens == expected


@pytest.mark.parametrize("declared", [0, -1, "512", 512.5])
def test_unusable_declared_limit_is_ignored(declared):
    model = build()
    model.tokenizer.model_max_length = declared

    model._configure_model_specific_settings()

    assert model._max_chunk_tokens == 1024


def test_max_length_in_the_call_wins_over_the_declared_limit():
    model = build(config_class=hf.BertConfig, positions=1024)
    text = " ".join(["word"] * 600 + ["end"])

    default = model.embed([text])
    longer = model.embed([text], tokenizer_config={"max_length": 1024})

    assert longer != default
