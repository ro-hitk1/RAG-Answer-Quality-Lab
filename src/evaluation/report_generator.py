
"""Generate CSV, JSON, and Markdown reports from RAG evaluation results."""

import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_CSV_FIELDS = [
    "question_id",
    "question",
    "answerability",
    "status",
    "error",
    "retrieved_k",
    "document_hit",
    "document_recall",
    "chunk_hit",
    "chunk_recall",
    "faithfulness_score",
    "answer",
    "supported_claims",
    "unsupported_claims",
    "faithfulness_reason",
    "judge_model",
    "sources",
    "retrieved_chunks",
    "claim_assessments",
]

METRIC_FIELDS = (
    "document_hit",
    "document_recall",
    "chunk_hit",
    "chunk_recall",
    "faithfulness_score",
)


def _validate_rows(rows: list[dict[str, Any]]) -> None:
    """Validate the evaluation result structure."""

    if not isinstance(rows, list):
        raise TypeError(
            "rows must be a list of result dictionaries."
        )

    for index, row in enumerate(rows):

        if not isinstance(row, dict):
            raise TypeError(
                f"rows[{index}] must be a dictionary."
            )

        if not all(isinstance(key, str) for key in row):
            raise TypeError(
                f"All keys in rows[{index}] must be strings."
            )


def _numeric_values(
    rows: list[dict[str, Any]],
    field: str
) -> list[float]:
    """Return validated numeric values for a metric."""

    values = []

    for row in rows:

        value = row.get(field)

        if value is None:
            continue

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise TypeError(
                f"Result field '{field}' must be numeric or None."
            )

        number = float(value)

        if not math.isfinite(number):
            raise ValueError(
                f"Result field '{field}' must be finite."
            )

        if not 0.0 <= number <= 1.0:
            raise ValueError(
                f"Result field '{field}' must be between 0 and 1."
            )

        values.append(number)

    return values


def summarize_results(
    rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Calculate macro-average evaluation metrics."""

    _validate_rows(rows)

    successful = [
        row for row in rows
        if row.get("status") == "success"
    ]

    summary = {
        "total_questions": len(rows),
        "successful_questions": len(successful),
        "failed_questions": len(rows) - len(successful),
    }

    # Calculate each metric independently.
    # This correctly excludes questions with undefined metrics.
    for field in METRIC_FIELDS:

        values = _numeric_values(rows, field)

        summary[f"{field}_mean"] = (
            mean(values) if values else None
        )

        summary[f"{field}_scored_questions"] = len(values)

    # Readable names for the final evaluation table.
    summary["document_hit_rate_at_k"] = (
        summary["document_hit_mean"]
    )

    summary["document_recall_at_k"] = (
        summary["document_recall_mean"]
    )

    summary["chunk_hit_rate_at_k"] = (
        summary["chunk_hit_mean"]
    )

    summary["chunk_recall_at_k"] = (
        summary["chunk_recall_mean"]
    )

    summary["mean_faithfulness"] = (
        summary["faithfulness_score_mean"]
    )

    summary["faithfulness_scored_questions"] = (
        summary["faithfulness_score_scored_questions"]
    )

    summary["retrieval_scored_questions"] = sum(
        any(
            row.get(field) is not None
            for field in (
                "document_hit",
                "document_recall",
                "chunk_hit",
                "chunk_recall",
            )
        )
        for row in rows
    )

    return summary


def _csv_value(value: Any) -> Any:
    """Serialize nested values for CSV compatibility."""

    if isinstance(value, (list, dict)):
        return json.dumps(
            value,
            ensure_ascii=False
        )

    return value


def _format_metric(value: float | None) -> str:
    """Format metric values for Markdown."""

    if value is None:
        return "N/A"

    return f"{value:.3f}"


def _markdown_cell(value: Any) -> str:
    """Prevent Markdown table formatting errors."""

    if value is None:
        return ""

    return (
        str(value)
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def write_reports(
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    top_k: int | None = None,
) -> dict[str, Any]:
    """
    Write the three evaluation reports.

    Output:
        results.csv
        results.json
        results_summary.md

    Returns:
        The aggregate summary dictionary.
    """

    _validate_rows(rows)

    output_path = Path(output_dir)
    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = summarize_results(rows)

    json_path = output_path / "results.json"
    csv_path = output_path / "results.csv"
    markdown_path = output_path / "results_summary.md"

    # --------------------------------------------------
    # 1. JSON report
    # --------------------------------------------------

    json_payload = {
        "summary": summary,
        "results": rows,
    }

    json_path.write_text(
        json.dumps(
            json_payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------
    # 2. CSV report
    # --------------------------------------------------

    fieldnames = sorted(
        set(DEFAULT_CSV_FIELDS).union(
            *(row.keys() for row in rows)
        )
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
            extrasaction="raise",
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                key: _csv_value(value)
                for key, value in row.items()
            })

    # --------------------------------------------------
    # 3. Markdown summary
    # --------------------------------------------------

    lines = [
        "# RAG Evaluation Results",
        "",
        f"- Questions evaluated: {summary['total_questions']}",
        f"- Successful questions: {summary['successful_questions']}",
        f"- Failed questions: {summary['failed_questions']}",
    ]

    if top_k is not None:
        lines.append(
            f"- Retrieval cutoff (K): {top_k}"
        )

    lines.extend([
        "",
        "## Aggregate Metrics",
        "",
        "Metric values are macro-averages across questions "
        "with a defined score. Values range from 0 to 1. "
        "N/A means no question was scored for that metric.",
        "",
        "| Metric | Mean score | Questions scored |",
        "|---|---:|---:|",

        f"| Document Hit Rate@K | "
        f"{_format_metric(summary['document_hit_rate_at_k'])} | "
        f"{summary['document_hit_scored_questions']} |",

        f"| Document Recall@K | "
        f"{_format_metric(summary['document_recall_at_k'])} | "
        f"{summary['document_recall_scored_questions']} |",

        f"| Chunk Hit Rate@K | "
        f"{_format_metric(summary['chunk_hit_rate_at_k'])} | "
        f"{summary['chunk_hit_scored_questions']} |",

        f"| Chunk Recall@K | "
        f"{_format_metric(summary['chunk_recall_at_k'])} | "
        f"{summary['chunk_recall_scored_questions']} |",

        f"| Mean Faithfulness | "
        f"{_format_metric(summary['mean_faithfulness'])} | "
        f"{summary['faithfulness_scored_questions']} |",

        "",
        "## Per-question Results",
        "",
        "| Question ID | Answerability | Status | "
        "Document Hit | Chunk Hit | Faithfulness |",
        "|---|---|---|---:|---:|---:|",
    ])

    for row in rows:

        lines.append(
            "| " + " | ".join([
                _markdown_cell(
                    row.get("question_id", "")
                ),
                _markdown_cell(
                    row.get("answerability", "")
                ),
                _markdown_cell(
                    row.get("status", "")
                ),
                _format_metric(
                    row.get("document_hit")
                ),
                _format_metric(
                    row.get("chunk_hit")
                ),
                _format_metric(
                    row.get("faithfulness_score")
                ),
            ]) + " |"
        )

    lines.extend([
        "",
        "## Metric Definitions",
        "",
        "- **Hit@K:** 1 when at least one expected ID "
        "appears in the top-K results; otherwise 0.",
        "- **Recall@K:** Fraction of expected IDs found "
        "in the top-K results.",
        "- **Faithfulness:** Proportion of factual answer "
        "claims judged supported by retrieved evidence.",
        "- Questions with no expected IDs are excluded "
        "from the corresponding retrieval metric.",
        "- Faithfulness is an automated LLM-judge estimate. "
        "It does not measure answer completeness or legal correctness.",
        "",
    ])

    markdown_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return summary
