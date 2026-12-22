"""Reranker providers for Esperanto."""

from typing import TYPE_CHECKING, Any

from .base import RerankerModel
from .jina import JinaRerankerModel
from .voyage import VoyageRerankerModel

if TYPE_CHECKING:
    from .transformers import TransformersRerankerModel

__all__ = [
    "RerankerModel",
    "JinaRerankerModel",
    "VoyageRerankerModel",
    "TransformersRerankerModel",
]


def __getattr__(name: str) -> Any:
    # Loaded on first use: the module imports torch and transformers when they
    # are installed, which takes seconds and is not needed by API providers.
    if name == "TransformersRerankerModel":
        from .transformers import TransformersRerankerModel

        return TransformersRerankerModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
