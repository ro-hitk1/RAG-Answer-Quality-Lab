"""Run retrieval and faithfulness evaluation over the fixed question set.

Supports full and selective runs, previous-result merging, cached retrieval/answer
reuse, optional regeneration of selected questions, durable checkpoints, and safe
stopping after provider rate limits.
"""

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
CHECKPOINT_FILENAME = "results_checkpoint.json"


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object and handle missing or invalid files."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Required evaluation file not found: {path}"
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path.name}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return data


def _index_items(
    data: dict[str, Any],
    path: Path,
) -> dict[str, dict[str, Any]]:
    """Validate and index dataset items by question ID."""
    items = data.get("items")
    if not isinstance(items, list):
        raise ValueError(f"{path.name} must contain an 'items' list.")

    indexed: dict[str, dict[str, Any]] = {}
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
    """Load questions and matching ground truth in original question order."""
    questions_data = _load_json(QUESTIONS_PATH)
    truth_data = _load_json(GROUND_TRUTH_PATH)

    questions_by_id = _index_items(questions_data, QUESTIONS_PATH)
    truth_by_id = _index_items(truth_data, GROUND_TRUTH_PATH)

    question_ids = set(questions_by_id)
    truth_ids = set(truth_by_id)
    if question_ids != truth_ids:
        raise ValueError(
            "Question IDs do not match between evaluation questions "
            "and ground truth. "
            f"Missing ground truth: {sorted(question_ids - truth_ids)}; "
            f"missing questions: {sorted(truth_ids - question_ids)}."
        )

    dataset = []
    for question_item in questions_data["items"]:
        question_id = question_item["question_id"].strip()
        question = question_item.get("evaluation_question")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Question {question_id} has an invalid evaluation_question."
            )

        truth = truth_by_id[question_id]
        for field in ("expected_document_ids", "expected_chunk_ids"):
            value = truth.get(field, [])
            if value is None:
                value = []
            if not isinstance(value, list):
                raise ValueError(
                    f"Ground truth {question_id}: '{field}' must be a list."
                )

        dataset.append((question_id, question.strip(), truth))

    if not dataset:
        raise ValueError("The evaluation question set is empty.")
    return dataset


def _compact_retrieved_chunks(
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve useful evidence details in evaluation output."""
    compact = []
    for chunk in retrieved_chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Every retrieved chunk must be a dictionary.")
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


def _load_result_rows(path: Path) -> list[dict[str, Any]]:
    """Load result rows from either a report JSON or checkpoint JSON."""
    if not path.is_file():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error

    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = payload.get("results")
    else:
        raise ValueError(f"{path.name} must contain an object or result list.")

    if not isinstance(rows, list):
        raise ValueError(f"{path.name} does not contain a results list.")

    validated = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"{path.name}: results[{index}] must be an object."
            )
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(
                f"{path.name}: results[{index}] has an invalid question_id."
            )
        validated.append(dict(row))
    return validated


def _merge_previous_rows(
    dataset: list[tuple[str, str, dict[str, Any]]],
    previous_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge old rows by question_id, rejecting duplicate IDs."""
    valid_ids = {item[0] for item in dataset}
    merged: dict[str, dict[str, Any]] = {}

    for row in previous_rows:
        question_id = row["question_id"].strip()
        if question_id not in valid_ids:
            # Ignore stale rows that are no longer part of the fixed dataset.
            continue
        if question_id in merged:
            raise ValueError(
                f"Previous results contain duplicate question_id {question_id}."
            )
        merged[question_id] = row

    return merged


def _save_checkpoint(
    output_path: Path,
    rows_by_id: dict[str, dict[str, Any]],
    dataset: list[tuple[str, str, dict[str, Any]]],
    top_k: int,
    last_question_id: str | None = None,
) -> None:
    """Atomically save the current merged rows."""
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / CHECKPOINT_FILENAME
    ordered_rows = [
        rows_by_id[question_id]
        for question_id, _, _ in dataset
        if question_id in rows_by_id
    ]

    payload = {
        "top_k": top_k,
        "last_question_id": last_question_id,
        "results": ordered_rows,
    }

    temporary_path = checkpoint_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(checkpoint_path)


def _is_rate_limit_error(error: BaseException) -> bool:
    """Recognize common provider rate-limit/quota error messages."""
    message = str(error).lower()
    markers = (
        "429",
        "rate limit",
        "rate_limit",
        "ratelimit",
        "tokens per day",
        "token limit",
        "quota exceeded",
        "resource_exhausted",
        "too many requests",
    )
    return any(marker in message for marker in markers)


def _base_row(
    question_id: str,
    question: str,
    truth: dict[str, Any],
    top_k: int,
) -> dict[str, Any]:
    """Build the stable result fields used by existing reports."""
    return {
        "question_id": question_id,
        "question": question,
        "answerability": truth.get("answerability"),
        "expected_document_ids": truth.get("expected_document_ids", []),
        "expected_chunk_ids": truth.get("expected_chunk_ids", []),
        "required_answer_points": truth.get("required_answer_points", []),
        "must_not_claim": truth.get("must_not_claim", []),
        "review_status": truth.get("review_status"),
        "top_k": top_k,
        "status": "started",
    }


def run_evaluation(
    top_k: int = DEFAULT_TOP_K,
    limit: int | None = None,
    output_dir: str | Path | None = None,
    start_index: int = 1,
    end_index: int | None = None,
    regenerate_selected: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Run selected questions (1-based, inclusive), merging with prior results.

    By default, successful rows are preserved and skipped. Incomplete rows reuse
    cached retrieval and answers where possible. When regenerate_selected is
    true, selected rows are reprocessed: cached retrieved chunks are reused,
    but answers are regenerated and faithfulness is judged again.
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
        not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
    ):
        raise ValueError("limit must be a positive integer or None.")
    if (
        not isinstance(start_index, int)
        or isinstance(start_index, bool)
        or start_index < 1
    ):
        raise ValueError("start_index must be a positive integer.")
    if end_index is not None and (
        not isinstance(end_index, int)
        or isinstance(end_index, bool)
        or end_index < 1
    ):
        raise ValueError("end_index must be a positive integer or None.")
    if limit is not None and (start_index != 1 or end_index is not None):
        raise ValueError("--limit cannot be combined with index-range arguments.")

    dataset = load_dataset()
    total_questions = len(dataset)

    if end_index is None:
        end_index = total_questions
    if end_index < start_index:
        raise ValueError("--end-index must be greater than or equal to --start-index.")
    if end_index > total_questions:
        raise ValueError(
            f"--end-index cannot exceed the dataset size ({total_questions})."
        )

    if limit is not None:
        selected_start, selected_end = 1, min(limit, total_questions)
    else:
        selected_start, selected_end = start_index, end_index

    selected_dataset = dataset[selected_start - 1:selected_end]

    destination = (
        Path(output_dir)
        if output_dir is not None
        else PROJECT_ROOT / "evaluation_results"
    )
    destination.mkdir(parents=True, exist_ok=True)

    # Load the published results first, then let a newer checkpoint override it.
    previous_rows = _load_result_rows(destination / "results.json")
    checkpoint_rows = _load_result_rows(destination / CHECKPOINT_FILENAME)

    rows_by_id = _merge_previous_rows(dataset, previous_rows)
    checkpoint_by_id = _merge_previous_rows(dataset, checkpoint_rows)
    rows_by_id.update(checkpoint_by_id)

    # A selective run must have the prior rows needed to create a complete report.
    selected_ids = {item[0] for item in selected_dataset}
    outside_ids = {item[0] for item in dataset} - selected_ids
    missing_outside = sorted(outside_ids - set(rows_by_id))
    if missing_outside:
        raise FileNotFoundError(
            "A selective evaluation requires existing results for questions "
            "outside the selected range. Missing: "
            f"{missing_outside}. Run a full evaluation first or point "
            "--output-dir to the folder containing the previous results.json."
        )

    # Load environment variables before importing API-backed modules.
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError(
            "GEMINI_API_KEY is missing from the project .env file."
        )
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY is missing from the project .env file."
        )

    from src.retrieval.retriever import retrieve
    from src.generation.answer_generator import generate_answer
    from src.evaluation.faithfulness_evaluator import score_answer

    print(
        f"Starting evaluation: Q{selected_start:03d}-Q{selected_end:03d} "
        f"({len(selected_dataset)} selected), top_k={top_k}",
        flush=True,
    )

    stopped_for_rate_limit = False

    for position, (question_id, question, truth) in enumerate(
        selected_dataset,
        start=selected_start,
    ):
        print(
            f"\n[{position}/{total_questions}] {question_id}: {question}",
            flush=True,
        )

        existing = rows_by_id.get(question_id, {})
        if existing.get("status") == "success" and not regenerate_selected:
            print("  Existing successful result preserved; skipping.", flush=True)
            continue

        row = _base_row(question_id, question, truth, top_k)
        row.update(existing)

        # Refresh authoritative question/ground-truth fields and requested K.
        row.update(_base_row(question_id, question, truth, top_k))
        row.pop("error", None)

        if regenerate_selected:
            # Keep retrieval evidence and retrieval metrics, but discard stale
            # generated-answer and judge outputs for this selected question.
            for key in (
                "answer",
                "sources",
                "generation_model",
                "generation_usage",
                "faithfulness_score",
                "supported_claims",
                "unsupported_claims",
                "unverifiable_claims",
                "claim_assessments",
                "faithfulness_reason",
                "judge_model",
            ):
                row.pop(key, None)

        # ------------------------------------------
        # STAGE 1: REUSE OR PERFORM RETRIEVAL
        # ------------------------------------------
        cached_chunks = row.get("retrieved_chunks")
        has_cached_retrieval = (
            isinstance(cached_chunks, list)
            and (
                "retrieved_k" in row
                or len(cached_chunks) > 0
            )
        )

        if has_cached_retrieval:
            retrieved = cached_chunks
            print(
                f"  Reusing {len(retrieved)} previously retrieved chunk(s).",
                flush=True,
            )
            # Ensure the metrics are present and internally consistent.
            if not all(
                key in row
                for key in (
                    "document_hit",
                    "document_recall",
                    "chunk_hit",
                    "chunk_recall",
                )
            ):
                row.update(evaluate_retrieval(
                    retrieved_chunks=retrieved,
                    expected_document_ids=truth.get("expected_document_ids", []),
                    expected_chunk_ids=truth.get("expected_chunk_ids", []),
                ))
        else:
            try:
                retrieved_raw = retrieve(question, top_k=top_k)
                if not isinstance(retrieved_raw, list):
                    raise TypeError(
                        "retrieve() must return a list of dictionaries."
                    )

                retrieved = _compact_retrieved_chunks(retrieved_raw)
                row.update(evaluate_retrieval(
                    retrieved_chunks=retrieved,
                    expected_document_ids=truth.get("expected_document_ids", []),
                    expected_chunk_ids=truth.get("expected_chunk_ids", []),
                ))
                row["retrieved_chunks"] = retrieved
                row["status"] = "retrieval_complete"
                print(
                    "  Retrieval complete: "
                    f"document_hit={row.get('document_hit')}, "
                    f"chunk_hit={row.get('chunk_hit')}",
                    flush=True,
                )
            except Exception as error:
                row["status"] = "retrieval_failed"
                row["error"] = f"{type(error).__name__}: {error}"
                rows_by_id[question_id] = row
                _save_checkpoint(
                    destination, rows_by_id, dataset, top_k, question_id
                )
                print(f"  RETRIEVAL ERROR: {row['error']}", flush=True)
                if _is_rate_limit_error(error):
                    stopped_for_rate_limit = True
                    print("  Rate limit detected; stopping safely.", flush=True)
                    break
                continue

        # ------------------------------------------
        # STAGE 2: REUSE OR GENERATE ANSWER
        # ------------------------------------------
        answer = row.get("answer")
        has_cached_answer = (
            isinstance(answer, str)
            and bool(answer.strip())
            and not regenerate_selected
        )

        if has_cached_answer:
            print("  Reusing previously generated answer.", flush=True)
        else:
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
                print("  Answer generation complete.", flush=True)
            except Exception as error:
                row["status"] = "answer_generation_failed"
                row["error"] = f"{type(error).__name__}: {error}"
                rows_by_id[question_id] = row
                _save_checkpoint(
                    destination, rows_by_id, dataset, top_k, question_id
                )
                print(f"  ANSWER GENERATION ERROR: {row['error']}", flush=True)
                if _is_rate_limit_error(error):
                    stopped_for_rate_limit = True
                    print("  Rate limit detected; stopping safely.", flush=True)
                    break
                continue

        # ------------------------------------------
        # STAGE 3: FAITHFULNESS JUDGING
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
                "unverifiable_claims",
                "claim_assessments",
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
            row.pop("error", None)
            print(
                "  Faithfulness judging complete: "
                f"score={row.get('faithfulness_score')}",
                flush=True,
            )
        except Exception as error:
            row["status"] = "faithfulness_judge_failed"
            row["error"] = f"{type(error).__name__}: {error}"
            print(
                f"  FAITHFULNESS JUDGE ERROR: {row['error']}",
                flush=True,
            )
            rows_by_id[question_id] = row
            _save_checkpoint(
                destination, rows_by_id, dataset, top_k, question_id
            )
            if _is_rate_limit_error(error):
                stopped_for_rate_limit = True
                print("  Rate limit detected; stopping safely.", flush=True)
                break
            continue

        rows_by_id[question_id] = row
        _save_checkpoint(
            destination, rows_by_id, dataset, top_k, question_id
        )

    # ------------------------------------------
    # STAGE 4: MERGED REPORT GENERATION
    # ------------------------------------------
    merged_rows = [
        rows_by_id[question_id]
        for question_id, _, _ in dataset
        if question_id in rows_by_id
    ]

    # Preserve the complete dataset in the report. A full run naturally has
    # every row; a selective run requires all out-of-range rows above.
    summary = write_reports(
        merged_rows,
        destination,
        top_k=top_k,
    )
    _save_checkpoint(
        destination,
        rows_by_id,
        dataset,
        top_k,
        last_question_id=None,
    )

    if stopped_for_rate_limit:
        print(
            "\nEvaluation stopped after a provider rate-limit error. "
            "Checkpoint and merged reports were saved.",
            flush=True,
        )
    else:
        print("\nEvaluation finished.", flush=True)

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Reports written to: {destination.resolve()}", flush=True)
    return merged_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate RAG retrieval hit-rate and answer faithfulness. "
            "Question indexes are 1-based and inclusive."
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
        help="Backward-compatible option: evaluate only the first N questions.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="First question index to evaluate (1-based, default: 1).",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        default=None,
        help="Last question index to evaluate (1-based, inclusive; default: all).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Evaluation output directory.",
    )
    parser.add_argument(
        "--regenerate-selected",
        action="store_true",
        help=(
            "Regenerate answers and re-evaluate selected questions while "
            "reusing their previously retrieved chunks."
        ),
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= MAX_TOP_K:
        parser.error("--top-k must be between 1 and 10.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.start_index < 1:
        parser.error("--start-index must be at least 1.")
    if args.end_index is not None and args.end_index < 1:
        parser.error("--end-index must be at least 1.")
    if args.limit is not None and (
        args.start_index != 1 or args.end_index is not None
    ):
        parser.error(
            "--limit cannot be combined with --start-index or --end-index."
        )

    run_evaluation(
        top_k=args.top_k,
        limit=args.limit,
        output_dir=args.output_dir,
        start_index=args.start_index,
        end_index=args.end_index,
        regenerate_selected=args.regenerate_selected,
    )


if __name__ == "__main__":
    main()
