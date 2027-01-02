"""Helpers for schema-driven structured outputs."""

import copy
import json
import logging
import re
import sys
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple, Type, Union, cast
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ValidationError

from esperanto.common_types.exceptions import (
    EmptyCompletionError,
    StructuredOutputValidationError,
)
from esperanto.common_types.response import ChatCompletion

logger = logging.getLogger(__name__)

# Tags inside JSON strings are data, so only skip leading thinking blocks.
_LEADING_THINK_BLOCKS = re.compile(r"^(?:\s*<think>.*?</think>)+", re.DOTALL)


@dataclass(frozen=True)
class ResolvedStructuredOutput:
    """Normalized structured output configuration."""

    mode: str
    response_format: Dict[str, Any]
    schema_source: Optional[Union[Type[BaseModel], Dict[str, Any]]] = None
    schema_name: Optional[str] = None
    @property
    def is_schema_mode(self) -> bool:
        """Whether this config enforces a JSON schema."""
        return self.mode == "json_schema"


def _is_pydantic_model_class(value: Any) -> bool:
    """Check whether a value is a Pydantic model class."""
    return isinstance(value, type) and issubclass(value, BaseModel)


def _validate_schema_name(name: Any) -> str:
    """Validate schema name and return normalized value."""
    if not isinstance(name, str):
        raise ValueError("structured['name'] must be a non-empty string")
    normalized = name.strip()
    if not normalized:
        raise ValueError("structured['name'] must be a non-empty string")

    # OpenAI-compatible schema name constraints.
    if len(normalized) > 64:
        raise ValueError("structured['name'] must be at most 64 characters")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", normalized):
        raise ValueError(
            "structured['name'] may only contain letters, digits, underscores, and dashes"
        )
    return normalized


def _validate_strict(strict: Any) -> bool:
    """Validate strict flag for schema mode."""
    if not isinstance(strict, bool):
        raise TypeError("structured['strict'] must be a boolean")
    return strict


# Keywords whose values are themselves schemas (or collections of schemas), and
# so must be walked when normalizing a JSON Schema tree.
_SCHEMA_MAP_KEYWORDS = ("properties", "$defs", "definitions", "patternProperties")
_SCHEMA_LIST_KEYWORDS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_VALUE_KEYWORDS = ("items", "not", "additionalProperties", "contains")


def _normalize_schema_for_strict(node: Any) -> bool:
    """Add ``additionalProperties: false`` to every object schema, in place.

    Returns whether the whole tree can satisfy OpenAI's strict mode, which
    demands two things of every object: ``additionalProperties: false`` (which
    we can always add) and a ``required`` array listing *every* property (which
    we must not fabricate — forcing an optional field to be required would
    change the caller's schema semantics).
    """
    if isinstance(node, list):
        return all([_normalize_schema_for_strict(item) for item in node])
    if not isinstance(node, dict):
        return True

    satisfiable = True
    properties = node.get("properties")
    if isinstance(properties, dict) or node.get("type") == "object":
        if "additionalProperties" not in node:
            node["additionalProperties"] = False
        if isinstance(properties, dict):
            required = node.get("required")
            required_names = set(required) if isinstance(required, list) else set()
            if set(properties) - required_names:
                satisfiable = False

    for keyword in _SCHEMA_MAP_KEYWORDS:
        child = node.get(keyword)
        if isinstance(child, dict):
            for value in child.values():
                satisfiable &= _normalize_schema_for_strict(value)
    for keyword in _SCHEMA_LIST_KEYWORDS:
        child = node.get(keyword)
        if isinstance(child, list):
            satisfiable &= _normalize_schema_for_strict(child)
    for keyword in _SCHEMA_VALUE_KEYWORDS:
        child = node.get(keyword)
        if isinstance(child, dict):
            satisfiable &= _normalize_schema_for_strict(child)

    return satisfiable


def _prepare_schema(schema_dict: Dict[str, Any], strict: bool, name: str) -> Tuple[Dict[str, Any], bool]:
    """Return a schema safe to send, plus the strict flag actually usable.

    OpenAI-family endpoints reject a ``strict: true`` json_schema request
    outright unless every object carries ``additionalProperties: false`` and a
    complete ``required`` array — Pydantic's ``model_json_schema()`` emits
    neither. We add the former (semantically free: the schema already lists the
    properties it wants) and, when a caller's optional fields make the latter
    impossible, downgrade to ``strict: false`` rather than fail the call or
    silently promote optional fields to required.

    Downgrading costs nothing in correctness: the response is still validated
    against the schema on our side by ``parse_structured_output_content``.
    Only a debug log records the downgrade.
    """
    prepared = copy.deepcopy(schema_dict)
    fully_strict = _normalize_schema_for_strict(prepared)
    if strict and not fully_strict:
        logger.debug(
            "structured output schema %r has optional properties, which OpenAI's "
            "strict mode forbids; sending strict=false. The response is still "
            "validated against the schema locally.",
            name,
        )
        return prepared, False
    return prepared, strict


def resolve_structured_output(structured: Any) -> Optional[ResolvedStructuredOutput]:
    """Normalize structured output configuration.

    Supports:
      - {"type": "json"} / {"type": "json_object"}
      - {"type": "json_schema", "schema": <Pydantic model class | JSON schema dict>}
      - "json" (alias of {"type": "json"})
    """
    if structured is None:
        return None

    if isinstance(structured, str):
        if structured == "json":
            return ResolvedStructuredOutput(
                mode="json_object",
                response_format={"type": "json_object"},
            )
        raise TypeError("structured parameter must be a dictionary")

    if not isinstance(structured, dict):
        raise TypeError("structured parameter must be a dictionary")

    structured_type = structured.get("type")
    if structured_type in ("json", "json_object"):
        return ResolvedStructuredOutput(
            mode="json_object",
            response_format={"type": "json_object"},
        )

    if structured_type != "json_schema":
        raise TypeError(
            "Invalid 'type' in structured dictionary. "
            "Expected 'json', 'json_object', or 'json_schema'."
        )

    if "schema" not in structured:
        raise ValueError("structured['schema'] is required when type='json_schema'")

    schema = structured["schema"]
    strict = _validate_strict(structured.get("strict", True))

    if _is_pydantic_model_class(schema):
        schema_name = structured.get("name", schema.__name__)
        schema_name = _validate_schema_name(schema_name)
        schema_dict, effective_strict = _prepare_schema(
            schema.model_json_schema(), strict, schema_name
        )
        return ResolvedStructuredOutput(
            mode="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema_dict,
                    "strict": effective_strict,
                },
            },
            schema_source=schema,
            schema_name=schema_name,
        )

    if isinstance(schema, dict):
        schema_name = structured.get("name", "structured_output")
        schema_name = _validate_schema_name(schema_name)
        schema_dict, effective_strict = _prepare_schema(schema, strict, schema_name)
        return ResolvedStructuredOutput(
            mode="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema_dict,
                    "strict": effective_strict,
                },
            },
            schema_source=schema,
            schema_name=schema_name,
        )

    raise TypeError(
        "structured['schema'] must be a Pydantic model class or JSON schema dictionary"
    )


def _format_jsonschema_path(path: Any) -> str:
    """Format a jsonschema error path into a readable JSON path."""
    if not path:
        return "$"
    parts = ["$"]
    for segment in path:
        if isinstance(segment, int):
            parts.append(f"[{segment}]")
        else:
            parts.append(f".{segment}")
    return "".join(parts)


def parse_structured_output_content(
    content: Optional[str],
    resolved: ResolvedStructuredOutput,
) -> Any:
    """Parse and validate model output content for schema mode."""
    if not resolved.is_schema_mode:
        return None

    schema_name = resolved.schema_name or "structured_output"
    raw_content = content or ""

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise StructuredOutputValidationError(
            schema_name=schema_name,
            errors=[f"Response content is not valid JSON: {exc.msg}"],
        ) from exc

    schema_source = resolved.schema_source
    if _is_pydantic_model_class(schema_source):
        model_cls = cast(Type[BaseModel], schema_source)
        try:
            return model_cls.model_validate(parsed)
        except ValidationError as exc:
            errors = [str(err) for err in exc.errors()]
            raise StructuredOutputValidationError(
                schema_name=schema_name,
                errors=errors or ["Pydantic validation failed"],
            ) from exc

    if isinstance(schema_source, dict):
        try:
            import jsonschema
        except ImportError:
            raise StructuredOutputValidationError(
                schema_name=schema_name,
                errors=[
                    "jsonschema is required to validate dict-based structured output schemas. "
                    "Install it with: pip install esperanto[validation]"
                ],
            )

        try:
            validator_cls = jsonschema.validators.validator_for(schema_source)
            validator_cls.check_schema(schema_source)
            validator = validator_cls(schema_source)
            validation_errors = sorted(
                validator.iter_errors(parsed),
                key=lambda err: list(err.absolute_path),
            )
        except jsonschema.exceptions.SchemaError as exc:
            raise StructuredOutputValidationError(
                schema_name=schema_name,
                errors=[f"Invalid JSON schema configuration: {exc.message}"],
            ) from exc

        if validation_errors:
            errors = [
                f"{_format_jsonschema_path(err.absolute_path)}: {err.message}"
                for err in validation_errors
            ]
            raise StructuredOutputValidationError(schema_name=schema_name, errors=errors)

        return parsed

    raise StructuredOutputValidationError(
        schema_name=schema_name,
        errors=["Unsupported schema configuration for parsing"],
    )


_SCHEMA_UNSUPPORTED_PATTERNS = (
    "not support",
    "unsupported",
    "must be 'text'",
    'must be "text"',
    "not implemented",
)


def is_json_schema_unsupported_error(error: Exception) -> bool:
    """Whether an error clearly indicates the endpoint can't do ``json_schema``.

    Shared across OpenAI-compatible providers (and OpenRouter) so the
    "schema mode not supported" signal is detected identically everywhere,
    letting providers raise one clear message instead of leaking the raw
    upstream error.
    """
    error_str = str(error).lower()
    if "json_schema" not in error_str:
        return False
    return any(pattern in error_str for pattern in _SCHEMA_UNSUPPORTED_PATTERNS)


def apply_structured_output(
    result: ChatCompletion,
    resolved: Optional[ResolvedStructuredOutput],
) -> ChatCompletion:
    """Validate structured responses and populate ``message.structured``.

    Centralizes the structured-output checks so every provider behaves
    identically. For any structured mode (``json_object`` or ``json_schema``),
    a choice with empty or whitespace-only content and no tool calls raises
    ``EmptyCompletionError`` instead of handing the caller an empty string.

    In schema mode, each choice's content is also parsed into
    ``message.structured``. When the model returns tool calls instead of JSON
    content, the choice is left alone and ``structured`` stays ``None``.
    Parsing runs per-choice, so multi-choice (``n>1``) responses each carry
    their own parsed object, surfaced at the top level via
    ``ChatCompletion.structured`` (first choice). No-op without a structured
    mode or without choices.
    """
    if not resolved or not result.choices:
        return result

    new_choices = []
    changed = False
    for choice in result.choices:
        message = choice.message
        # Tool-calls guard: a structured response that returns tool calls has
        # no JSON content to parse — leave structured as None instead of raising.
        if message.tool_calls:
            new_choices.append(choice)
            continue
        content = _LEADING_THINK_BLOCKS.sub("", message.content or "")
        if not content.strip():
            raise EmptyCompletionError(
                model=result.model, finish_reason=choice.finish_reason
            )
        if not resolved.is_schema_mode:
            new_choices.append(choice)
            continue
        parsed = parse_structured_output_content(content, resolved)
        new_message = message.model_copy(update={"structured": parsed})
        new_choices.append(choice.model_copy(update={"message": new_message}))
        changed = True

    if not changed:
        return result
    return result.model_copy(update={"choices": new_choices})


_LANGCHAIN_FINISH_REASONS = {
    "stop": "stop",
    "end_turn": "stop",
    "stop_sequence": "stop",
    "complete": "stop",
    "length": "length",
    "max_tokens": "length",
    "max_token": "length",
    "content_filter": "content_filter",
    "refusal": "content_filter",
    "safety": "content_filter",
    "recitation": "content_filter",
    "blocklist": "content_filter",
    "prohibited_content": "content_filter",
    "spii": "content_filter",
    "image_safety": "content_filter",
    "image_prohibited_content": "content_filter",
    "image_recitation": "content_filter",
    "tool_use": "tool_calls",
    "tool_calls": "tool_calls",
    "tool_call": "tool_calls",
}

_GUARDED_LANGCHAIN_CLASSES: "WeakKeyDictionary[type, type]" = WeakKeyDictionary()


def _normalize_langchain_finish_reason(raw: Any) -> Optional[str]:
    if hasattr(raw, "name") and isinstance(raw.name, str):
        raw = raw.name
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    if not normalized:
        return None
    return _LANGCHAIN_FINISH_REASONS.get(normalized, normalized)


def _extract_langchain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _extract_langchain_finish_reason(
    generation: Any, llm_output: Optional[Dict[str, Any]]
) -> Optional[str]:
    message = getattr(generation, "message", None)
    sources = (
        getattr(generation, "generation_info", None),
        getattr(message, "response_metadata", None),
        llm_output,
    )
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in ("finish_reason", "stop_reason", "done_reason"):
            reason = _normalize_langchain_finish_reason(source.get(key))
            if reason is not None:
                return reason
    return None


def _raise_if_openai_finish_reason_error(exc: Exception, model_name: str) -> None:
    openai_mod = sys.modules.get("openai")
    if openai_mod is None:
        return
    length_err = getattr(openai_mod, "LengthFinishReasonError", None)
    if isinstance(length_err, type) and isinstance(exc, length_err):
        raise EmptyCompletionError(model=model_name, finish_reason="length") from exc
    filter_err = getattr(openai_mod, "ContentFilterFinishReasonError", None)
    if isinstance(filter_err, type) and isinstance(exc, filter_err):
        raise EmptyCompletionError(
            model=model_name, finish_reason="content_filter"
        ) from exc


def _validate_langchain_chat_result(result: Any, model_name: str) -> Any:
    generations = getattr(result, "generations", None) or ()
    llm_output = getattr(result, "llm_output", None)
    for generation in generations:
        message = getattr(generation, "message", None)
        if message is None:
            continue
        if getattr(message, "tool_calls", None):
            continue
        text = _LEADING_THINK_BLOCKS.sub(
            "", _extract_langchain_text(getattr(message, "content", ""))
        )
        if not text.strip():
            finish_reason = _extract_langchain_finish_reason(generation, llm_output)
            raise EmptyCompletionError(model=model_name, finish_reason=finish_reason)
    return result


def wrap_langchain_structured_output(chat_model: Any, model_name: str) -> Any:
    """Wrap a LangChain chat model so empty structured answers raise ``EmptyCompletionError``."""
    try:
        from langchain_core.language_models.chat_models import BaseChatModel
    except ImportError:
        return chat_model
    if not isinstance(chat_model, BaseChatModel):
        return chat_model

    from pydantic import PrivateAttr

    base_cls = type(chat_model)
    if getattr(base_cls, "_esperanto_structured_guard", False):
        object.__setattr__(chat_model, "_esperanto_model_name", model_name)
        return chat_model

    guarded_cls = _GUARDED_LANGCHAIN_CLASSES.get(base_cls)
    if guarded_cls is None:

        class _StructuredGuardedChatModel(base_cls):  # type: ignore[valid-type, misc]
            _esperanto_structured_guard: ClassVar[bool] = True
            _esperanto_model_name: str = PrivateAttr(default="")

            def _resolved_model_name(self) -> str:
                return (
                    self._esperanto_model_name
                    or getattr(self, "model_name", None)
                    or getattr(self, "model", None)
                    or getattr(self, "deployment_name", None)
                    or ""
                )

            def _generate_with_cache(self, *args: Any, **kwargs: Any) -> Any:
                model_name = self._resolved_model_name()
                try:
                    result = super()._generate_with_cache(*args, **kwargs)
                except Exception as exc:
                    _raise_if_openai_finish_reason_error(exc, model_name)
                    raise
                return _validate_langchain_chat_result(result, model_name)

            async def _agenerate_with_cache(self, *args: Any, **kwargs: Any) -> Any:
                model_name = self._resolved_model_name()
                try:
                    result = await super()._agenerate_with_cache(*args, **kwargs)
                except Exception as exc:
                    _raise_if_openai_finish_reason_error(exc, model_name)
                    raise
                return _validate_langchain_chat_result(result, model_name)

        _StructuredGuardedChatModel.__name__ = base_cls.__name__
        _StructuredGuardedChatModel.__qualname__ = base_cls.__qualname__
        _StructuredGuardedChatModel.__module__ = base_cls.__module__
        guarded_cls = _StructuredGuardedChatModel
        _GUARDED_LANGCHAIN_CLASSES[base_cls] = guarded_cls

    object.__setattr__(chat_model, "__class__", guarded_cls)
    object.__setattr__(chat_model, "_esperanto_model_name", model_name)
    return chat_model
