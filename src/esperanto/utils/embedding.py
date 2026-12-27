"""Embedding validation utilities."""

from typing import Any, List


def validate_and_decode_embedding(idx: int, raw: Any) -> List[float]:
    """Validate and decode a raw embedding value from a provider response.

    Raises RuntimeError if the embedding is null, empty, or contains null values.
    """
    if raw is None or len(raw) == 0 or any(v is None for v in raw):
        raise RuntimeError(
            f"Embedding at index {idx} is null, empty, or contains null values. "
            "This typically happens when the input is too short or contains only special tokens. "
            "Consider filtering very short inputs before embedding."
        )
    return [float(v) for v in raw]


def decode_embedding_batch(
    response_data: Any, expected_count: int, *, offset: int = 0
) -> List[List[float]]:
    """Decode OpenAI-style data rows in input order, with batch-local indices.

    ``offset`` is the position of the batch's first text in the caller's input.
    Pass the number of vectors already decoded, or errors in later batches point
    at the wrong text.
    """
    error = f"Invalid embedding response for batch starting at index {offset}"
    rows = response_data.get("data") if isinstance(response_data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RuntimeError(f"{error}: expected a list of data rows")
    if len(rows) != expected_count:
        raise RuntimeError(f"{error}: expected {expected_count} rows, got {len(rows)}")

    if any("index" in row for row in rows):
        by_index = {}
        for row in rows:
            index = row.get("index")
            if not isinstance(index, int) or isinstance(index, bool):
                raise RuntimeError(f"{error}: every row must have an integer index")
            if not 0 <= index < expected_count:
                raise RuntimeError(f"{error}: index outside the batch")
            if index in by_index:
                raise RuntimeError(f"{error}: duplicate index")
            by_index[index] = row
        rows = [by_index[i] for i in range(expected_count)]

    vectors = []
    for pos, row in enumerate(rows, start=offset):
        raw = row.get("embedding")
        if raw is not None and (not isinstance(raw, list) or any(isinstance(v, bool) for v in raw)):
            raise RuntimeError(f"Invalid embedding at index {pos}: expected a vector")
        try:
            vectors.append(validate_and_decode_embedding(pos, raw))
        except (TypeError, ValueError, OverflowError):
            # Float conversion errors can include the raw value.
            raise RuntimeError(f"Invalid embedding at index {pos}") from None
    return vectors
