
"""Evaluate retrieved document and chunk IDs against ground truth."""

from typing import Any


def _normalize_ids(
    values: list[str] | None,
    field_name: str
) -> set[str]:
    """Validate and normalize a list of expected IDs."""

    if values is None:
        return set()

    if isinstance(values, str) or not isinstance(values, list):
        raise TypeError(f"{field_name} must be a list of IDs.")

    return {
        str(value).strip()
        for value in values
        if value is not None and str(value).strip()
    }


def evaluate_retrieval(
    retrieved_chunks: list[dict[str, Any]],
    expected_document_ids: list[str],
    expected_chunk_ids: list[str],
) -> dict[str, Any]:
    """
    Calculate document and chunk Hit@K and Recall@K.

    Hit@K:
        1 if at least one expected ID is retrieved, otherwise 0.

    Recall@K:
        Fraction of expected IDs present in retrieved results.

    Empty expected-ID lists return None, so they are excluded
    from metric averages rather than counted as perfect scores.
    """

    if not isinstance(retrieved_chunks, list):
        raise TypeError("retrieved_chunks must be a list.")

    expected_docs = _normalize_ids(
        expected_document_ids,
        "expected_document_ids"
    )

    expected_chunks = _normalize_ids(
        expected_chunk_ids,
        "expected_chunk_ids"
    )

    retrieved_docs = set()
    retrieved_chunk_ids = set()

    for index, chunk in enumerate(retrieved_chunks):

        if not isinstance(chunk, dict):
            raise TypeError(
                f"retrieved_chunks[{index}] must be a dictionary."
            )

        document_id = chunk.get("document_id")
        chunk_id = chunk.get("chunk_id")

        if document_id is not None and str(document_id).strip():
            retrieved_docs.add(str(document_id).strip())

        if chunk_id is not None and str(chunk_id).strip():
            retrieved_chunk_ids.add(str(chunk_id).strip())

    matched_docs = expected_docs & retrieved_docs
    matched_chunks = expected_chunks & retrieved_chunk_ids

    return {
        "retrieved_k": len(retrieved_chunks),

        "document_hit": (
            int(bool(matched_docs))
            if expected_docs else None
        ),

        "document_recall": (
            len(matched_docs) / len(expected_docs)
            if expected_docs else None
        ),

        "chunk_hit": (
            int(bool(matched_chunks))
            if expected_chunks else None
        ),

        "chunk_recall": (
            len(matched_chunks) / len(expected_chunks)
            if expected_chunks else None
        ),

        "matched_document_ids": sorted(matched_docs),
        "matched_chunk_ids": sorted(matched_chunks),

        "retrieved_document_ids": sorted(retrieved_docs),
        "retrieved_chunk_ids": sorted(retrieved_chunk_ids),

        "missing_document_ids": sorted(
            expected_docs - retrieved_docs
        ),

        "missing_chunk_ids": sorted(
            expected_chunks - retrieved_chunk_ids
        ),
    }
