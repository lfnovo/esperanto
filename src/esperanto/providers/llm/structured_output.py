"""Helpers for schema-driven structured outputs."""

import copy
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Type, Union, cast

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
    Follows ARCHITECTURE.md, "Model Quirks vs Unsupported Features" — sanitize
    the request with a debug log rather than make users learn the quirk.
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


def resolve_structured_output(
    structured: Any,
    *,
    allow_string_json_alias: bool = False,
) -> Optional[ResolvedStructuredOutput]:
    """Normalize structured output configuration.

    Supports:
      - {"type": "json"} / {"type": "json_object"}
      - {"type": "json_schema", "schema": <Pydantic model class | JSON schema dict>}
      - "json" (optional alias, when allow_string_json_alias=True)
    """
    if structured is None:
        return None

    if isinstance(structured, str):
        if allow_string_json_alias and structured == "json":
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
