
"""Evaluation dashboard for the RAG Answer Quality Lab."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASELINE_RESULTS_PATH = (
    PROJECT_ROOT
    / "evaluation_results"
    / "full_run_50q_baseline"
    / "results.json"
)

CURRENT_RESULTS_PATH = (
    PROJECT_ROOT
    / "evaluation_results"
    / "full_run_50q"
    / "results.json"
)

# Verified original 50-question baseline.
# Used only if the archived baseline JSON is unavailable.

ORIGINAL_BASELINE = {
    "total_questions": 50,
    "successful_questions": 50,
    "failed_questions": 0,
    "document_hit_rate_at_k": 1.000,
    "document_hit_scored_questions": 48,
    "document_recall_at_k": 0.9423611111111111,
    "document_recall_scored_questions": 48,
    "chunk_hit_rate_at_k": 0.875,
    "chunk_hit_scored_questions": 48,
    "chunk_recall_at_k": 0.7601495726495726,
    "chunk_recall_scored_questions": 48,
    "mean_faithfulness": 0.8830634920634921,
    "faithfulness_scored_questions": 50,
    "retrieval_scored_questions": 48,
}

# Original faithfulness scores before targeted regression tests.

REGRESSION_BASELINE = {
    "Q041": 0.3333333333333333,
    "Q045": 0.0,
    "Q050": 0.5,
}


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Evaluation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# 3. DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_json(path_string: str) -> dict[str, Any] | None:
    """Load a JSON evaluation report."""

    path = Path(path_string)

    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            return None

        return data

    except (OSError, json.JSONDecodeError):
        return None


def get_summary(
    data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract the aggregate evaluation summary."""

    if not isinstance(data, dict):
        return {}

    summary = data.get("summary", {})

    return summary if isinstance(summary, dict) else {}


def get_results(
    data: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Extract individual question results."""

    if not isinstance(data, dict):
        return []

    results = data.get("results", [])

    if not isinstance(results, list):
        return []

    return [
        row for row in results
        if isinstance(row, dict)
    ]


def metric_value(
    summary: dict[str, Any],
    primary_key: str,
    fallback_key: str | None = None,
) -> float | None:
    """Read a numeric metric safely."""

    value = summary.get(primary_key)

    if value is None and fallback_key:
        value = summary.get(fallback_key)

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    return None


def format_metric(value: float | None) -> str:
    """Format a metric for display."""

    if value is None:
        return "N/A"

    return f"{value:.3f}"


def valid_score(value: Any) -> bool:
    """Check whether a value is a valid faithfulness score."""

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0.0 <= float(value) <= 1.0
    )


# --------------------------------------------------
# 4. LOAD BASELINE AND CURRENT RESULTS
# --------------------------------------------------

baseline_data = load_json(str(BASELINE_RESULTS_PATH))
current_data = load_json(str(CURRENT_RESULTS_PATH))

baseline_results = get_results(baseline_data)
current_results = get_results(current_data)

baseline_summary_from_file = get_summary(baseline_data)

# Prefer the archived original evaluation.
# Use verified historical metrics if the archive is unavailable.

if baseline_data is not None and baseline_summary_from_file:
    baseline_summary = baseline_summary_from_file
    using_archived_baseline = True
else:
    baseline_summary = ORIGINAL_BASELINE
    using_archived_baseline = False


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📊 Evaluation Dashboard")

    st.caption(
        "RAG retrieval and answer-quality evaluation"
    )

    st.divider()

    st.markdown("### Benchmark Configuration")

    st.markdown(
        """
        - Evaluation questions: 50
        - Retrieval cutoff: K = 5
        - Document corpus: 20 HR policy files
        - Evaluation type: Offline report analysis
        """
    )

    st.divider()

    if st.button(
        "Refresh Evaluation Data",
        use_container_width=True,
    ):
        load_json.clear()
        st.rerun()

    st.divider()

    st.caption(
        "This dashboard reads saved evaluation reports. "
        "It does not trigger Gemini or Groq API calls."
    )


# --------------------------------------------------
# 6. DASHBOARD HEADER
# --------------------------------------------------

st.title("Evaluation Dashboard")

st.markdown(
    """
    Analyze retrieval performance and answer faithfulness
    across the original 50-question evaluation dataset.
    """
)

st.info(
    """
    The primary benchmark uses the original, consistent
    50-question evaluation. Targeted regression experiments
    are displayed separately.
    """
)


# --------------------------------------------------
# 7. DATA SOURCE VALIDATION
# --------------------------------------------------

if not using_archived_baseline:

    st.warning(
        "The archived baseline file was not found. "
        "The dashboard is using the previously verified original "
        "baseline metrics. Verify that "
        "`evaluation_results/full_run_50q_baseline/results.json` "
        "exists before publishing."
    )

if current_data is None:

    st.warning(
        "The latest evaluation report could not be loaded. "
        "Targeted regression details may be unavailable."
    )


# --------------------------------------------------
# 8. OVERALL EVALUATION SUMMARY
# --------------------------------------------------

st.subheader("Overall Evaluation Summary")

baseline_total = baseline_summary.get(
    "total_questions",
    50,
)

baseline_success = baseline_summary.get(
    "successful_questions",
    50,
)

baseline_failed = baseline_summary.get(
    "failed_questions",
    0,
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Questions Evaluated",
        baseline_total,
    )

with col2:
    st.metric(
        "Successful Questions",
        baseline_success,
    )

with col3:
    st.metric(
        "Failed Questions",
        baseline_failed,
    )

st.divider()


# --------------------------------------------------
# 9. RETRIEVAL METRICS
# --------------------------------------------------

st.subheader("Retrieval Performance")

st.caption(
    "Retrieval metrics are macro-averages across questions "
    "with defined expected document or chunk IDs."
)

document_hit = metric_value(
    baseline_summary,
    "document_hit_rate_at_k",
    "document_hit_mean",
)

document_recall = metric_value(
    baseline_summary,
    "document_recall_at_k",
    "document_recall_mean",
)

chunk_hit = metric_value(
    baseline_summary,
    "chunk_hit_rate_at_k",
    "chunk_hit_mean",
)

chunk_recall = metric_value(
    baseline_summary,
    "chunk_recall_at_k",
    "chunk_recall_mean",
)

doc_hit_count = baseline_summary.get(
    "document_hit_scored_questions",
    48,
)

doc_recall_count = baseline_summary.get(
    "document_recall_scored_questions",
    48,
)

chunk_hit_count = baseline_summary.get(
    "chunk_hit_scored_questions",
    48,
)

chunk_recall_count = baseline_summary.get(
    "chunk_recall_scored_questions",
    48,
)

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Document Hit Rate@5",
        format_metric(document_hit),
        help=(
            f"Questions scored: {doc_hit_count}. "
            "Measures whether at least one expected document "
            "appeared in the top five retrieved results."
        ),
    )

    st.metric(
        "Document Recall@5",
        format_metric(document_recall),
        help=(
            f"Questions scored: {doc_recall_count}. "
            "Measures the fraction of expected documents "
            "retrieved in the top five results."
        ),
    )

with col2:

    st.metric(
        "Chunk Hit Rate@5",
        format_metric(chunk_hit),
        help=(
            f"Questions scored: {chunk_hit_count}. "
            "Measures whether at least one expected chunk "
            "appeared in the top five retrieved results."
        ),
    )

    st.metric(
        "Chunk Recall@5",
        format_metric(chunk_recall),
        help=(
            f"Questions scored: {chunk_recall_count}. "
            "Measures the fraction of expected chunks "
            "retrieved in the top five results."
        ),
    )


# --------------------------------------------------
# 10. RETRIEVAL COMPARISON CHART
# --------------------------------------------------

st.markdown(
    "#### Document-Level vs Chunk-Level Retrieval"
)

retrieval_chart_data = pd.DataFrame(
    {
        "Metric": [
            "Document Hit@5",
            "Document Recall@5",
            "Chunk Hit@5",
            "Chunk Recall@5",
        ],
        "Score": [
            document_hit,
            document_recall,
            chunk_hit,
            chunk_recall,
        ],
    }
).dropna()

if not retrieval_chart_data.empty:

    # Use the metric names as the chart index.
    retrieval_chart_data = retrieval_chart_data.set_index(
        "Metric"
    )

    # Compatible with Streamlit versions that do not support
    # the y_min and y_max arguments.
    st.bar_chart(
        retrieval_chart_data,
        height=300,
    )

else:
    st.info(
        "Retrieval chart data is unavailable."
    )

st.caption(
    "The difference between document-level and chunk-level "
    "scores indicates that retrieving the correct document "
    "does not always guarantee retrieving the exact relevant passage."
)

st.divider()


# --------------------------------------------------
# 11. FAITHFULNESS PERFORMANCE
# --------------------------------------------------

st.subheader("Answer Faithfulness")

faithfulness = metric_value(
    baseline_summary,
    "mean_faithfulness",
    "faithfulness_score_mean",
)

faithfulness_count = baseline_summary.get(
    "faithfulness_scored_questions",
    50,
)

col1, col2 = st.columns([1, 2])

with col1:

    st.metric(
        "Mean Faithfulness",
        format_metric(faithfulness),
    )

    st.caption(
        f"Questions scored: {faithfulness_count}"
    )

    st.markdown(
        """
        Faithfulness estimates the proportion of factual
        claims judged to be supported by retrieved evidence.
        """
    )

with col2:

    if faithfulness is not None:

        st.progress(
            max(0.0, min(1.0, faithfulness)),
            text=f"Mean faithfulness: {faithfulness:.1%}",
        )

        st.caption(
            "This is an automated LLM-judge estimate. "
            "It does not measure answer completeness or legal correctness."
        )

st.divider()


# --------------------------------------------------
# 12. PER-QUESTION FAITHFULNESS DISTRIBUTION
# --------------------------------------------------

st.subheader("Faithfulness Score Distribution")

faithfulness_values = [
    float(row["faithfulness_score"])
    for row in baseline_results
    if valid_score(row.get("faithfulness_score"))
]

if faithfulness_values:

    bins = [
        0.0,
        0.25,
        0.50,
        0.75,
        1.000001,
    ]

    labels = [
        "0.00–0.24",
        "0.25–0.49",
        "0.50–0.74",
        "0.75–1.00",
    ]

    score_buckets = pd.cut(
        pd.Series(faithfulness_values),
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=False,
    )

    distribution = (
        score_buckets.value_counts(sort=False)
        .rename_axis("Faithfulness Range")
        .to_frame("Questions")
    )

    st.bar_chart(
        distribution,
        height=260,
    )

    st.caption(
        f"Distribution based on {len(faithfulness_values)} "
        "questions with defined faithfulness scores."
    )

else:

    st.info(
        "Per-question faithfulness data is unavailable. "
        "Check the archived baseline results.json."
    )

st.divider()


# --------------------------------------------------
# 13. PERFORMANCE BY ANSWERABILITY
# --------------------------------------------------

st.subheader("Performance by Answerability")

if baseline_results:

    answerability_df = pd.DataFrame([
        {
            "Answerability": row.get(
                "answerability",
                "Unknown",
            ),
            "Faithfulness": row.get(
                "faithfulness_score"
            ),
            "Status": row.get(
                "status",
                "Unknown",
            ),
        }
        for row in baseline_results
    ])

    answerability_df["Faithfulness"] = pd.to_numeric(
        answerability_df["Faithfulness"],
        errors="coerce",
    )

    grouped = (
        answerability_df
        .dropna(subset=["Faithfulness"])
        .groupby("Answerability", observed=True)
        .agg(
            Questions=("Faithfulness", "count"),
            Mean_Faithfulness=("Faithfulness", "mean"),
        )
        .reset_index()
    )

    if not grouped.empty:

        grouped["Mean_Faithfulness"] = (
            grouped["Mean_Faithfulness"].round(3)
        )

        st.dataframe(
            grouped,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No answerability-level faithfulness data is available."
        )

else:

    st.info(
        "Archived question-level results are required for this section."
    )

st.divider()


# --------------------------------------------------
# 14. TARGETED REGRESSION EXPERIMENTS
# --------------------------------------------------

st.subheader("Targeted Regression Experiments")

st.markdown(
    """
    Three initially weak cases were regenerated using the revised
    answer-generation instructions and updated faithfulness judge.

    Existing retrieved chunks were reused. These experiments are
    presented separately from the original 50-question benchmark.
    """
)

current_results_by_id = {
    str(row.get("question_id")): row
    for row in current_results
    if row.get("question_id") is not None
}

regression_rows = []

for question_id, original_score in REGRESSION_BASELINE.items():

    updated_row = current_results_by_id.get(question_id)

    if updated_row is not None:

        updated_score = updated_row.get(
            "faithfulness_score"
        )

        if not valid_score(updated_score):
            updated_score = None

    else:

        updated_score = None

    regression_rows.append({
        "Question ID": question_id,
        "Original Score": original_score,
        "Updated Score": updated_score,
    })


regression_df = pd.DataFrame(regression_rows)

if not regression_df.empty:

    regression_display = regression_df.copy()

    regression_display["Original Score"] = (
        regression_display["Original Score"].map(
            lambda value: f"{value:.3f}"
        )
    )

    regression_display["Updated Score"] = (
        regression_display["Updated Score"].map(
            lambda value: (
                f"{value:.3f}"
                if valid_score(value)
                else "Not available"
            )
        )
    )

    st.dataframe(
        regression_display,
        use_container_width=True,
        hide_index=True,
    )

    chart_df = (
        regression_df
        .set_index("Question ID")
        .copy()
    )

    if chart_df["Updated Score"].notna().any():

        st.markdown(
            "#### Original vs Updated Faithfulness"
        )

        # No y_min/y_max arguments.
        st.bar_chart(
            chart_df,
            height=280,
        )

    st.caption(
        "These are three targeted regression tests, not a "
        "consistent new 50-question benchmark."
    )

st.divider()


# --------------------------------------------------
# 15. EVALUATION STATUS
# --------------------------------------------------

st.subheader("Evaluation Status")

status_col1, status_col2, status_col3 = st.columns(3)

with status_col1:

    st.metric(
        "Total Questions",
        baseline_total,
    )

with status_col2:

    st.metric(
        "Successful",
        baseline_success,
    )

with status_col3:

    st.metric(
        "Failed",
        baseline_failed,
    )


# --------------------------------------------------
# 16. METRIC DEFINITIONS
# --------------------------------------------------

with st.expander(
    "Understanding the Evaluation Metrics"
):

    st.markdown(
        """
        **Document Hit@K**

        Measures whether at least one expected document
        was retrieved in the top K results.

        **Document Recall@K**

        Measures the fraction of expected documents
        retrieved in the top K results.

        **Chunk Hit@K**

        Measures whether at least one expected chunk
        was retrieved in the top K results.

        **Chunk Recall@K**

        Measures the fraction of expected chunks
        retrieved in the top K results.

        **Faithfulness**

        Measures the proportion of factual answer claims
        judged to be supported by retrieved evidence.

        All reported metrics range from 0 to 1.

        Questions with no expected retrieval IDs are excluded
        from the corresponding retrieval metrics.
        """
    )


# --------------------------------------------------
# 17. DATA PROVENANCE
# --------------------------------------------------

with st.expander(
    "Evaluation Data Sources"
):

    st.markdown("**Original benchmark**")

    st.code(
        str(BASELINE_RESULTS_PATH),
        language="text",
    )

    st.markdown("**Latest evaluation results**")

    st.code(
        str(CURRENT_RESULTS_PATH),
        language="text",
    )

    st.caption(
        "The original benchmark and targeted regression experiments "
        "are kept separate to avoid mixing evaluation configurations."
    )


# --------------------------------------------------
# 18. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Answer Quality Lab | Evaluation Dashboard"
)
