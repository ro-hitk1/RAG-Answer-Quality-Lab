
"""Integration wrapper for answer-faithfulness evaluation."""

from typing import Any

from src.evaluation.judge import evaluate_faithfulness


def score_answer(
    question: str,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
    model: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate answer faithfulness using the Groq-based judge.
    """

    return evaluate_faithfulness(
        question=question,
        answer=answer,
        retrieved_chunks=retrieved_chunks,
        model=model,
    )
