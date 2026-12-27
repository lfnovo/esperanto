"""Base embedding model interface."""

import logging
import re
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Iterator, List, Mapping, Optional

from esperanto.common_types import Model
from esperanto.common_types.task_type import EmbeddingTaskType
from esperanto.utils.connect import (
    HttpConnectionMixin,
    _DefaultConfig,
    _warn_private_config,
)


@dataclass
class EmbeddingModel(HttpConnectionMixin, ABC):
    """Base class for all embedding models."""

    # Per-provider hard ceiling on how many texts a single embedding request may
    # contain. 0 means the provider imposes no cap (send the whole list in one
    # request). Providers override this with their API's documented limit; the
    # base class uses it to auto-batch large inputs so switching providers never
    # breaks otherwise-correct user code (decision D-004).
    MAX_BATCH_SIZE: ClassVar[int] = 0
    # Name of the provider's request field for ``output_dimensions``. Used by
    # ``_get_api_kwargs`` when "output_dimensions" is in SUPPORTED_FEATURES.
    OUTPUT_DIMENSIONS_PARAM: ClassVar[str] = "output_dimensions"
    # Options consumed on our side. ``_get_api_kwargs`` keeps them out of the
    # request body; a provider with local options of its own extends the set.
    CLIENT_CONFIG_KEYS: ClassVar[frozenset[str]] = HttpConnectionMixin.CLIENT_CONFIG_KEYS | frozenset(
        {"model_name", "api_key", "base_url", "organization", "embed_batch_size", "_profile_name", "_config"}
    )

    api_key: Optional[str] = field(default=None, repr=False)
    base_url: Optional[str] = None
    model_name: Optional[str] = None
    organization: Optional[str] = None
    config: Optional[Dict[str, Any]] = field(default=None, repr=False)
    _config: Dict[str, Any] = field(default_factory=_DefaultConfig, repr=False)

    def __post_init__(self):
        """Initialize configuration after dataclass initialization."""
        _warn_private_config(self)
        # Initialize config with default values
        self._config = {
            "model_name": self.model_name,
        }

        # Update with any provided config
        if hasattr(self, "config") and self.config:
            self._config.update(self.config)
            self._apply_config_attributes(self._config)

        # Extract task-aware settings from config
        self.task_type = self._config.get("task_type")
        self.late_chunking = self._config.get("late_chunking", False)
        self.output_dimensions = self._config.get("output_dimensions")
        self.truncate_at_max_length = self._config.get("truncate_at_max_length", True)

        if self.task_type is not None:
            self.task_type = self._parse_task_type(self.task_type)

    @staticmethod
    def _parse_task_type(task_type: Any) -> EmbeddingTaskType:
        """Convert a configured task_type to the enum, or raise ``ValueError``."""
        candidates = [task_type]
        if isinstance(task_type, str):
            # Accept underscores instead of dots for backward compatibility
            candidates.append(task_type.replace("_", "."))
        for candidate in candidates:
            try:
                return EmbeddingTaskType(candidate)
            except ValueError:
                continue
        valid = ", ".join(repr(task.value) for task in EmbeddingTaskType)
        raise ValueError(f"Invalid task_type {task_type!r}. Valid values: {valid}")

    @abstractmethod
    def embed(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Create embeddings for the given texts.

        Args:
            texts: List of texts to create embeddings for.
            **kwargs: Additional arguments to pass to the embedding API.

        Returns:
            List of embeddings, one for each input text.
        """
        pass

    @abstractmethod
    async def aembed(self, texts: List[str], **kwargs) -> List[List[float]]:
        """Create embeddings for the given texts asynchronously.

        Args:
            texts: List of texts to create embeddings for.
            **kwargs: Additional arguments to pass to the embedding API.

        Returns:
            List of embeddings, one for each input text.
        """
        pass

    def get_model_name(self) -> str:
        """Get the model name.

        Returns:
            str: The model name.
        """
        # First try to get from config
        model_name = self._config.get("model_name")
        if model_name:
            return model_name

        # If not in config, use default
        return self._get_default_model()

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text for embedding.

        Based on Microsoft Azure OpenAI best practices but useful for all providers.
        Normalizes spacing, removes unwanted characters, and cleans up punctuation.

        Args:
            text: The text to clean and normalize.

        Returns:
            The cleaned and normalized text.
        """
        # Normalize spacing - replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)

        # Remove spaces before punctuation
        text = re.sub(r'\s+([.,])', r'\1', text)

        # Remove repeated punctuation (multiple dots)
        text = re.sub(r'\.{2,}', '.', text)

        # Replace newlines and carriage returns with spaces
        text = re.sub(r'[\n\r]+', ' ', text)

        # Strip to clean up after replacements
        return text.strip()

    def _apply_task_optimization(self, texts: List[str]) -> List[str]:
        """Apply task-specific optimization to texts (base implementation).

        This default implementation adds task-specific prefixes for providers
        that don't have native task optimization support. Providers with native
        support should override this method to return texts unchanged.

        Args:
            texts: List of texts to optimize.

        Returns:
            List of optimized texts.
        """
        if not self.task_type or self.task_type == EmbeddingTaskType.DEFAULT:
            return texts

        # Default implementation: add task-specific prefix
        prefix_map = {
            EmbeddingTaskType.RETRIEVAL_QUERY: "query: ",
            EmbeddingTaskType.RETRIEVAL_DOCUMENT: "passage: ",
            EmbeddingTaskType.SIMILARITY: "similarity: ",
            EmbeddingTaskType.CLASSIFICATION: "classify: ",
            EmbeddingTaskType.CLUSTERING: "cluster: ",
            EmbeddingTaskType.CODE_RETRIEVAL: "code: ",
            EmbeddingTaskType.QUESTION_ANSWERING: "question: ",
            EmbeddingTaskType.FACT_VERIFICATION: "verify: "
        }

        prefix = prefix_map.get(self.task_type, "")
        if prefix:
            return [prefix + text for text in texts]
        return texts

    def _apply_late_chunking(self, texts: List[str], max_chunk_size: int = 512) -> List[str]:
        """Apply late chunking if enabled (base implementation).

        This is a simple implementation for providers without native support.
        Providers with sophisticated chunking should override this method.

        Args:
            texts: List of texts to chunk.
            max_chunk_size: Maximum size of each chunk in characters.

        Returns:
            List of chunked texts.
        """
        if not self.late_chunking:
            return texts

        chunked = []
        for text in texts:
            # Simple chunking by sentence boundaries or max length
            if len(text) <= max_chunk_size:
                chunked.append(text)
            else:
                # Split by sentences first
                sentences = text.split('. ')
                current_chunk = ""

                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    # Add period back if it was removed
                    if not sentence.endswith('.'):
                        sentence += '.'

                    # Check if adding this sentence would exceed max size
                    if current_chunk and len(current_chunk) + len(sentence) + 1 > max_chunk_size:
                        chunked.append(current_chunk.strip())
                        current_chunk = sentence
                    else:
                        current_chunk = (current_chunk + " " + sentence).strip()

                # Add the last chunk
                if current_chunk:
                    chunked.append(current_chunk.strip())

        return chunked

    def _log_unsupported_feature(self, feature: str) -> None:
        """Log when a feature isn't supported by this provider.

        Args:
            feature: Name of the unsupported feature.
        """
        # Silent logging - providers can override if they want to log
        pass

    def _serialize_config_for_api(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize config values for API calls.

        Converts enum values to their string representations for JSON serialization.

        Args:
            config: Configuration dictionary that may contain enum values.

        Returns:
            Serialized configuration dictionary.
        """
        serialized = {}
        for key, value in config.items():
            if isinstance(value, EmbeddingTaskType):
                # Convert enum to string value
                serialized[key] = value.value
            else:
                serialized[key] = value
        return serialized

    def _filter_unsupported_params(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Filter out parameters not supported by this provider.

        Args:
            kwargs: Configuration dictionary with all parameters.

        Returns:
            Filtered dictionary with only supported parameters.
        """
        # Define known advanced features
        advanced_features = ["task_type", "late_chunking", "output_dimensions", "truncate_at_max_length"]

        # If provider doesn't explicitly support advanced features, remove them
        supported_features = getattr(self.__class__, 'SUPPORTED_FEATURES', [])
        if not supported_features:
            for feature in advanced_features:
                kwargs.pop(feature, None)
        else:
            # Remove features not in the supported list
            for feature in advanced_features:
                if feature not in supported_features:
                    kwargs.pop(feature, None)

        return kwargs

    def _get_api_kwargs(self) -> Dict[str, Any]:
        """Get kwargs for API calls, filtering out provider-specific args.

        This is a base implementation that providers can override or use directly.

        Returns:
            Filtered and serialized kwargs ready for API calls.
        """
        # Preserve provider-specific API options unless consumed locally.
        kwargs = {key: value for key, value in self._config.items() if key not in self.CLIENT_CONFIG_KEYS}

        # Filter out unsupported advanced features
        kwargs = self._filter_unsupported_params(kwargs)

        # Send output_dimensions under the provider's own field name. A field
        # already set by its native name in the config wins.
        output_dimensions = kwargs.pop("output_dimensions", None)
        if output_dimensions is not None:
            kwargs.setdefault(self.OUTPUT_DIMENSIONS_PARAM, output_dimensions)

        # Serialize enums to string values
        kwargs = self._serialize_config_for_api(kwargs)

        return kwargs

    def _max_embed_batch_size(self) -> int:
        """Return the provider's ceiling, or zero when it has no ceiling.

        This is ``MAX_BATCH_SIZE`` unless a subclass overrides it: the
        OpenAI-compatible provider returns its profile's value when set.
        """
        return self.MAX_BATCH_SIZE

    def _get_embed_batch_size(self) -> Optional[int]:
        """Resolve the effective number of texts to send per embedding request.

        Returns the batch size, or ``None`` when no chunking should be applied
        (the whole input goes in a single request). The provider ceiling comes
        from ``_max_embed_batch_size()`` (0 = no cap); users may lower it via
        ``config={"embed_batch_size": N}``.

        Resolution rules:
        - unset → the ceiling from ``_max_embed_batch_size()`` (or ``None`` if zero);
        - ``N`` above the ceiling → clamped to the ceiling with a
          ``logging.debug`` message;
        - ``N`` not a positive integer → ``ValueError``.
        """
        ceiling = self._max_embed_batch_size()
        override = self._config.get("embed_batch_size")
        if override is not None:
            if not isinstance(override, int) or isinstance(override, bool) or override <= 0:
                raise ValueError(
                    f"embed_batch_size must be a positive integer, got {override!r}"
                )
            if 0 < ceiling < override:
                logging.debug(
                    "embed_batch_size=%s exceeds %s batch ceiling=%s; clamping to %s",
                    override,
                    type(self).__name__,
                    ceiling,
                    ceiling,
                )
                return ceiling
            return override
        return ceiling if ceiling > 0 else None

    def _resolve_option(self, option: str, call_options: Mapping[str, Any]) -> Any:
        """Return the option given in the call, or the model's own value.

        ``None`` in the call means "not given"; ``False`` turns the option off.
        """
        value = call_options.get(option)
        return getattr(self, option) if value is None else value

    def _warn_unsupported_options(self, call_options: Mapping[str, Any]) -> None:
        """Warn about options the caller turned on and this provider lacks.

        Support comes from ``SUPPORTED_FEATURES``. An option of the call wins over
        the config, and ``None`` means "not given" in both.
        """
        supported = getattr(type(self), "SUPPORTED_FEATURES", ())
        for option in ("late_chunking", "truncate_at_max_length"):
            value = call_options.get(option)
            if value is None:
                value = self._config.get(option)
            if value and option not in supported:
                # stacklevel=4: this helper, then _iter_embed_batches, then
                # embed/aembed, then the caller.
                warnings.warn(
                    f"The {self.provider!r} embedding provider does not support "
                    f"{option!r} in Esperanto, so the vectors may be computed "
                    f"without it. Esperanto 3.0 will raise an error. Remove the "
                    f"option, or use a provider that supports it.",
                    UserWarning,
                    stacklevel=4,
                )

    def _iter_embed_batches(
        self, texts: List[str], call_options: Optional[Mapping[str, Any]] = None
    ) -> Iterator[List[str]]:
        """Yield successive slices of ``texts`` respecting the resolved batch size.

        Warns first about options this provider does not support. Pass the
        ``**kwargs`` of ``embed``/``aembed`` as ``call_options`` so options given
        in the call are checked along with the config.

        Empty input yields nothing, so callers make zero API calls. When batching
        is disabled or the input already fits, the whole list is yielded once.

        Every provider that calls an API sends its requests through this loop
        instead of writing its own. Moving the loop itself into the base class, as decision D-024
        asks, is discussed in #398.
        """
        if not texts:
            return
        self._warn_unsupported_options(call_options or {})
        size = self._get_embed_batch_size()
        if not size or size >= len(texts):
            yield list(texts)
            return
        for start in range(0, len(texts), size):
            yield texts[start : start + size]

    @property
    @abstractmethod
    def provider(self) -> str:
        """Get the provider name."""
        pass

    @property
    def models(self) -> List[Model]:
        """List all available models for this provider.

        .. deprecated:: 2.8.0
            The `.models` property is deprecated and will be removed in 3.0.
            Use `AIFactory.get_provider_models(provider_name)` instead for static
            model discovery without creating provider instances.

        Returns:
            List[Model]: List of available models
        """
        warnings.warn(
            f"The `.models` property is deprecated and will be removed in 3.0. "
            f"Use AIFactory.get_provider_models('{self.provider}') instead for static "
            f"model discovery without creating provider instances.",
            DeprecationWarning,
            stacklevel=2
        )
        return self._get_models()

    @abstractmethod
    def _get_models(self) -> List[Model]:
        """Internal method to get available models.

        This method should be implemented by providers. The public `.models` property
        will emit a deprecation warning and call this method.

        Returns:
            List[Model]: List of available models
        """
        pass

    @abstractmethod
    def _get_default_model(self) -> str:
        """Get the default model name.

        Returns:
            str: The default model name.
        """
        pass

    def _get_provider_type(self) -> str:
        """Return provider type for timeout configuration.

        Returns:
            str: "embedding" for embedding providers
        """
        return "embedding"
