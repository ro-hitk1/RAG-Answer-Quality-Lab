
"""Run retrieval and faithfulness evaluation over the fixed question set."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.evaluation.report_generator import write_reports
from src.evaluation.retrieval_evaluator import evaluate_retrieval


QUESTIONS_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "evaluation_questions.json"
)

GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "ground_truth.json"
)

DEFAULT_TOP_K = 5
MAX_TOP_K = 10


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object and handle missing or invalid files."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Required evaluation file not found: {path}"
        )

    try:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path.name}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError(
            f"{path.name} must contain a JSON object."
        )

    return data


def _index_items(
    data: dict[str, Any],
    path: Path
) -> dict[str, dict[str, Any]]:
    """Validate and index dataset items by question ID."""

    items = data.get("items")

    if not isinstance(items, list):
        raise ValueError(
            f"{path.name} must contain an 'items' list."
        )

    indexed = {}

    for index, item in enumerate(items):

        if not isinstance(item, dict):
            raise ValueError(
                f"{path.name}: items[{index}] must be an object."
            )

        question_id = item.get("question_id")

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(
                f"{path.name}: items[{index}] has an invalid question_id."
            )

        question_id = question_id.strip()

        if question_id in indexed:
            raise ValueError(
                f"{path.name}: duplicate question_id '{question_id}'."
            )

        indexed[question_id] = item

    return indexed


def load_dataset() -> list[tuple[str, str, dict[str, Any]]]:
    """
    Load evaluation questions and matching ground truth.

    Returns:
        List of (question_id, question, ground_truth) tuples.
    """

    questions_data = _load_json(QUESTIONS_PATH)
    truth_data = _load_json(GROUND_TRUTH_PATH)

    questions_by_id = _index_items(
        questions_data,
        QUESTIONS_PATH
    )

    truth_by_id = _index_items(
        truth_data,
        GROUND_TRUTH_PATH
    )

    question_ids = set(questions_by_id)
    truth_ids = set(truth_by_id)

    if question_ids != truth_ids:

        missing_truth = sorted(question_ids - truth_ids)
        missing_questions = sorted(truth_ids - question_ids)

        raise ValueError(
            "Question IDs do not match between evaluation questions "
            "and ground truth. "
            f"Missing ground truth: {missing_truth}; "
            f"missing questions: {missing_questions}."
        )

    dataset = []

    # Preserve the original order of evaluation_questions.json.
    for question_item in questions_data["items"]:

        question_id = question_item["question_id"].strip()

        question = question_item.get("evaluation_question")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Question {question_id} has an invalid evaluation_question."
            )

        truth = truth_by_id[question_id]

        for field in (
            "expected_document_ids",
            "expected_chunk_ids"
        ):
            value = truth.get(field, [])

            if value is None:
                value = []

            if not isinstance(value, list):
                raise ValueError(
                    f"Ground truth {question_id}: "
                    f"'{field}' must be a list."
                )

        dataset.append((
            question_id,
            question.strip(),
            truth
        ))

    if not dataset:
        raise ValueError("The evaluation question set is empty.")

    return dataset


def _compact_retrieved_chunks(
    retrieved_chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Preserve useful evidence details in the evaluation output."""

    compact = []

    for chunk in retrieved_chunks:

        compact.append({
            "chunk_id": chunk.get("chunk_id"),
            "document_id": chunk.get("document_id"),
            "source_file": chunk.get("source_file"),
            "page_number": chunk.get("page_number"),
            "chunk_index": chunk.get("chunk_index"),
            "similarity": chunk.get("similarity"),
            "content": chunk.get("content", ""),
        })

    return compact


def run_evaluation(
    top_k: int = DEFAULT_TOP_K,
    limit: int | None = None,
    output_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Execute retrieval, answer generation, and faithfulness evaluation.
    """

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= MAX_TOP_K
    ):
        raise ValueError(
            f"top_k must be an integer between 1 and {MAX_TOP_K}."
        )

    if limit is not None and (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError(
            "limit must be a positive integer or None."
        )

    # Load environment variables before importing the answer generator.
    # answer_generator.py initializes its Groq client at import time.
    load_dotenv(
        PROJECT_ROOT / ".env",
        override=True
    )

    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError(
            "GEMINI_API_KEY is missing from the project .env file."
        )

    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY is missing from the project .env file."
        )

    # Import API-backed components only after loading environment variables.
    from src.retrieval.retriever import retrieve
    from src.generation.answer_generator import generate_answer
    from src.evaluation.faithfulness_evaluator import score_answer

    dataset = load_dataset()

    if limit is not None:
        dataset = dataset[:limit]

    print(
        f"Starting evaluation: {len(dataset)} question(s), "
        f"top_k={top_k}",
        flush=True
    )

    rows = []

    for index, (question_id, question, truth) in enumerate(
        dataset,
        start=1
    ):

        print(
            f"\n[{index}/{len(dataset)}] {question_id}: {question}",
            flush=True
        )

        row = {
            "question_id": question_id,
            "question": question,
            "answerability": truth.get("answerability"),

            "expected_document_ids": truth.get(
                "expected_document_ids", []
            ),

            "expected_chunk_ids": truth.get(
                "expected_chunk_ids", []
            ),

            "required_answer_points": truth.get(
                "required_answer_points", []
            ),

            "must_not_claim": truth.get(
                "must_not_claim", []
            ),

            "review_status": truth.get("review_status"),
            "top_k": top_k,
            "status": "started",
        }

        # ------------------------------------------
        # STAGE 1: RETRIEVAL EVALUATION
        # ------------------------------------------

        try:

            retrieved = retrieve(
                question,
                top_k=top_k
            )

            if not isinstance(retrieved, list):
                raise TypeError(
                    "retrieve() must return a list of dictionaries."
                )

            retrieval_metrics = evaluate_retrieval(
                retrieved_chunks=retrieved,
                expected_document_ids=truth.get(
                    "expected_document_ids", []
                ),
                expected_chunk_ids=truth.get(
                    "expected_chunk_ids", []
                ),
            )

            row.update(retrieval_metrics)

            row["retrieved_chunks"] = (
                _compact_retrieved_chunks(retrieved)
            )

            row["status"] = "retrieval_complete"

            print(
                "  Retrieval complete: "
                f"document_hit={row.get('document_hit')}, "
                f"chunk_hit={row.get('chunk_hit')}",
                flush=True
            )

        except Exception as error:

            row["status"] = "retrieval_failed"

            row["error"] = (
                f"{type(error).__name__}: {error}"
            )

            print(
                f"  RETRIEVAL ERROR: {row['error']}",
                flush=True
            )

            rows.append(row)
            continue

        # ------------------------------------------
        # STAGE 2: ANSWER GENERATION
        # ------------------------------------------

        try:

            answer_result = generate_answer(
                question,
                top_k=top_k,
                retrieved_chunks_override=retrieved,
            )

            if not isinstance(answer_result, dict):
                raise TypeError(
                    "generate_answer() must return a dictionary."
                )

            answer = answer_result.get("answer")

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(
                    "generate_answer() returned an empty answer."
                )

            row.update({
                "answer": answer,
                "sources": answer_result.get("sources", []),
                "generation_model": answer_result.get("model"),
                "generation_usage": answer_result.get("usage"),
            })

            row["status"] = "answer_generated"

            print(
                "  Answer generation complete.",
                flush=True
            )

        except Exception as error:

            row["status"] = "answer_generation_failed"

            row["error"] = (
                f"{type(error).__name__}: {error}"
            )

            print(
                f"  ANSWER GENERATION ERROR: {row['error']}",
                flush=True
            )

            rows.append(row)
            continue

        # ------------------------------------------
        # STAGE 3: FAITHFULNESS EVALUATION
        # ------------------------------------------

        try:

            judge_result = score_answer(
                question=question,
                answer=answer,
                retrieved_chunks=retrieved,
            )

            if not isinstance(judge_result, dict):
                raise TypeError(
                    "score_answer() must return a dictionary."
                )

            required_fields = {
                "faithfulness_score",
                "supported_claims",
                "unsupported_claims",
                "faithfulness_reason",
                "judge_model",
            }

            missing_fields = required_fields - set(judge_result)

            if missing_fields:
                raise ValueError(
                    "Faithfulness evaluator is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            row.update(judge_result)

            row["status"] = "success"

            print(
                "  Faithfulness judging complete: "
                f"score={row.get('faithfulness_score')}",
                flush=True
            )

        except Exception as error:

            row["status"] = "faithfulness_judge_failed"

            row["error"] = (
                f"{type(error).__name__}: {error}"
            )

            print(
                f"  FAITHFULNESS JUDGE ERROR: {row['error']}",
                flush=True
            )

        rows.append(row)

    # ------------------------------------------
    # STAGE 4: REPORT GENERATION
    # ------------------------------------------

    destination = (
        Path(output_dir)
        if output_dir is not None
        else PROJECT_ROOT / "evaluation_results"
    )

    summary = write_reports(
        rows,
        destination,
        top_k=top_k,
    )

    print("\nEvaluation finished.", flush=True)

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        flush=True
    )

    print(
        f"Reports written to: {destination.resolve()}",
        flush=True
    )

    return rows, summary


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate RAG retrieval hit-rate and answer faithfulness."
        )
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of retrieved chunks (1-10, default: 5).",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional evaluation output directory.",
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= MAX_TOP_K:
        parser.error("--top-k must be between 1 and 10.")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")

    run_evaluation(
        top_k=args.top_k,
        limit=args.limit,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
