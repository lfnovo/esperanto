"""Offline tests for late chunking in several scripts, on a small random model."""

import asyncio
import threading
import time
import unicodedata
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
hf = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("esperanto.providers.embedding.transformers")

LIMIT = 512
LETTERS = [chr(code) for code in range(0x20, 0x3100)] + list("你好世界吗是的很长没有标点！？")

# Every sentence is shorter than a quarter of the limit.
SENTENCES = {
    "arabic": "هذه جملة قصيرة عن العراق. ",
    "arabic question": "أين تقع مدينة النجف؟ ",
    "urdu": "یہ ایک چھوٹا جملہ ہے۔ ",
    "hindi": "यह एक छोटा वाक्य है। ",
    "russian": "Это короткое предложение. ",
    "chinese": "你好世界。",
    "chinese question": "你好世界吗？",
    "quoted": 'он сказал "да." ',
    "lowercase english": "this is a short sentence. ",
}


@pytest.fixture
def model():
    """Create the provider with a tokenizer that makes one token of each character."""
    vocab = {"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3}
    for letter in LETTERS:
        vocab.setdefault(letter, len(vocab))
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Split("", "isolated")
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 2), ("</s>", 3)]
    )
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        model_input_names=["input_ids", "attention_mask"],
    )
    torch.manual_seed(0)
    network = hf.AutoModel.from_config(
        hf.BertConfig(
            vocab_size=len(vocab),
            max_position_embeddings=LIMIT,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=1,
            intermediate_size=8,
        )
    )
    with (
        patch.object(
            transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer
        ),
        patch.object(transformers.AutoModel, "from_pretrained", return_value=network),
    ):
        return transformers.TransformersEmbeddingModel(
            model_name="local/test", device="cpu", config={"late_chunking": True}
        )


def token_counts(model, chunks):
    return [len(model.tokenizer(chunk)["input_ids"]) for chunk in chunks]


def without_spaces(text):
    return "".join(text.split())


@pytest.mark.parametrize("sentence", SENTENCES.values(), ids=SENTENCES.keys())
def test_long_text_is_split_between_sentences(model, sentence):
    text = (sentence * (2500 // len(sentence))).strip()

    chunks = model._apply_late_chunking([text])

    assert max(token_counts(model, chunks)) <= LIMIT
    assert without_spaces("".join(chunks)) == without_spaces(text)
    assert all(chunk.endswith(sentence.strip()) for chunk in chunks)
    assert all(chunk.startswith(sentence.strip()) for chunk in chunks)


@pytest.mark.parametrize("word", ["كلمة", "word", "слово"])
def test_text_without_punctuation_is_split_between_words(model, word):
    text = " ".join([word] * 600)

    chunks = model._apply_late_chunking([text])

    assert max(token_counts(model, chunks)) <= LIMIT
    assert " ".join(chunks) == text


@pytest.mark.parametrize("unit", ["没有标点", "กี่", "كَلِمَة", "a", "-", "👍🏽"])
def test_text_without_spaces_or_punctuation_is_split(model, unit):
    text = unit * 1500

    chunks = model._apply_late_chunking([text])

    assert max(token_counts(model, chunks)) <= LIMIT
    assert "".join(chunks) == text
    # A combining mark stays with its letter.
    assert not any(unicodedata.category(chunk[0]) == "Mn" for chunk in chunks)


# The two special tokens count, so 510 letters fill the limit.
@pytest.mark.parametrize("length, expected", [(0, 1), (1, 1), (510, 1), (511, 2)])
def test_limit_counts_special_tokens(model, length, expected):
    text = "م" * length

    chunks = model._apply_late_chunking([text])

    assert len(chunks) == expected
    assert "".join(chunks) == text


def test_chunks_that_fit_do_not_change(model, monkeypatch):
    # English has more than four characters per token, so its chunks fit.
    monkeypatch.setattr(model, "_count_tokens", lambda text: len(text) // 5)
    text = " ".join(f"Sentence number {n} is here." for n in range(300))

    sentences = model._split_into_sentences(text)

    assert model._apply_late_chunking([text]) == model._create_simple_chunks(sentences)


@pytest.mark.parametrize("sentence", ["هذه جملة قصيرة. ", "你好世界。"])
@pytest.mark.parametrize("use_async", [False, True])
async def test_the_end_of_a_long_text_reaches_the_vector(model, sentence, use_async):
    text = (sentence * 300).strip()
    other = text[:-20] + "z" * 20

    if use_async:
        vectors = await model.aembed([text, "word", other])
    else:
        vectors = model.embed([text, "word", other])

    assert len(vectors) == 3
    assert vectors[0] != pytest.approx(vectors[2], abs=1e-6)


async def test_concurrent_calls_use_the_tokenizer_one_at_a_time(model):
    # A fast tokenizer stores the truncation setting, so two calls at once could
    # encode with each other's.
    tokenize, busy, overlaps = model.tokenizer, threading.Lock(), []

    def slow(*args, **kwargs):
        free = busy.acquire(blocking=False)
        overlaps.append(not free)
        time.sleep(0.005)
        encoded = tokenize(*args, **kwargs)
        if free:
            busy.release()
        return encoded

    model.tokenizer = slow
    texts = ["هذه جملة قصيرة. " * 60]
    results = await asyncio.gather(*(model.aembed(texts) for _ in range(4)))

    assert not any(overlaps)
    assert results == [results[0]] * 4
