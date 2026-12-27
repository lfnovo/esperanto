"""The Transformers embedding cache directory reaches the loaders, not os.environ."""

import os
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
transformers = pytest.importorskip("esperanto.providers.embedding.transformers")

MODULE = "esperanto.providers.embedding.transformers"


def _construct(**kwargs):
    cls = transformers.TransformersEmbeddingModel
    with (
        patch(f"{MODULE}.AutoTokenizer.from_pretrained") as tokenizer,
        patch(f"{MODULE}.AutoModel.from_pretrained", return_value=MagicMock()) as model,
        patch.object(cls, "_configure_model_specific_settings"),
        patch.object(cls, "_initialize_advanced_features"),
    ):
        cls(model_name="local/test", device="cpu", **kwargs)
    return tokenizer, model


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_cache_dir": "/tmp/esperanto-cache"},
        {"config": {"model_cache_dir": "/tmp/esperanto-cache"}},
    ],
    ids=["argument", "config"],
)
def test_cache_dir_reaches_loaders(kwargs):
    environ = dict(os.environ)

    tokenizer, model = _construct(**kwargs)

    assert tokenizer.call_args.kwargs["cache_dir"] == "/tmp/esperanto-cache"
    assert model.call_args.kwargs["cache_dir"] == "/tmp/esperanto-cache"
    assert dict(os.environ) == environ


def test_no_cache_dir_keeps_library_default():
    tokenizer, model = _construct()

    assert tokenizer.call_args.kwargs["cache_dir"] is None
    assert model.call_args.kwargs["cache_dir"] is None
