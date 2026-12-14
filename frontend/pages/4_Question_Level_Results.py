
"""Question-level results explorer for the RAG Answer Quality Lab."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASELINE_PATH = (
    PROJECT_ROOT
    / "evaluation_results"
    / "full_run_50q_baseline"
    / "results.json"
)

CURRENT_PATH = (
    PROJECT_ROOT
    / "evaluation_results"
    / "full_run_50q"
    / "results.json"
)


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Question-Level Results",
    page_icon="📋",
    layout="wide",
)


# --------------------------------------------------
# 3. DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_results(path_string: str) -> dict[str, Any] | None:
    """Load an evaluation JSON report."""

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


def get_result_rows(
    data: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Extract individual evaluation records."""

    if not isinstance(data, dict):
        return []

    rows = data.get("results", [])

    if not isinstance(rows, list):
        return []

    return [
        row for row in rows
        if isinstance(row, dict)
    ]


def valid_score(value: Any) -> bool:
    """Check whether a metric is a valid score between zero and one."""

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0.0 <= float(value) <= 1.0
    )


def display_score(value: Any) -> str:
    """Format a numeric score."""

    if valid_score(value):
        return f"{float(value):.3f}"

    return "N/A"


def safe_text(value: Any) -> str:
    """Convert a value into readable text."""

    if value is None:
        return "Not available"

    if isinstance(value, str):
        return value

    return str(value)


# --------------------------------------------------
# 4. CLAIM ASSESSMENT HELPERS
# --------------------------------------------------

def get_claim_assessments(
    row: dict[str, Any],
) -> list[dict[str, Any]]:
    """Read structured claim assessments."""

    assessments = row.get("claim_assessments", [])

    if isinstance(assessments, list) and assessments:
        return [
            item for item in assessments
            if isinstance(item, dict)
        ]

    # Backward-compatible fallback for older result records.
    fallback = []

    for claim in row.get("supported_claims", []) or []:
        if isinstance(claim, str):
            fallback.append({
                "claim": claim,
                "classification": "supported",
                "supporting_chunk_ids": [],
                "reason": "No detailed reason available.",
            })

    for claim in row.get("unsupported_claims", []) or []:
        if isinstance(claim, str):
            fallback.append({
                "claim": claim,
                "classification": "contradicted",
                "supporting_chunk_ids": [],
                "reason": "No detailed reason available.",
            })

    for claim in row.get("unverifiable_claims", []) or []:
        if isinstance(claim, str):
            fallback.append({
                "claim": claim,
                "classification": "unverifiable",
                "supporting_chunk_ids": [],
                "reason": "No detailed reason available.",
            })

    return fallback


def normalize_classification(
    assessment: dict[str, Any],
) -> str:
    """Determine a claim's classification."""

    classification = assessment.get("classification")

    if classification in {
        "supported",
        "contradicted",
        "unverifiable",
    }:
        return classification

    if assessment.get("supported") is True:
        return "supported"

    if assessment.get("supported") is False:
        return "contradicted"

    return "unverifiable"


# --------------------------------------------------
# 5. EVIDENCE DISPLAY
# --------------------------------------------------

def display_sources(
    sources: Any,
    retrieved_chunks: list[dict[str, Any]],
) -> None:
    """Display citations and their supporting passages."""

    if not isinstance(sources, list) or not sources:
        st.info("No source citations were recorded for this question.")
        return

    chunks_by_id = {
        str(chunk.get("chunk_id")): chunk
        for chunk in retrieved_chunks
        if isinstance(chunk, dict)
        and chunk.get("chunk_id") is not None
    }

    st.markdown("#### Source Citations")

    for index, source in enumerate(sources, start=1):

        if not isinstance(source, dict):
            continue

        source_id = (
            source.get("source_id")
            or source.get("citation_id")
            or f"C{index}"
        )

        filename = source.get(
            "source_file",
            "Unknown source",
        )

        chunk_id = source.get("chunk_id")

        page = source.get("page_number")

        page_label = (
            f"Page {page}"
            if page not in (None, -1)
            else "Page unavailable"
        )

        with st.expander(
            f"[{source_id}] {filename} — {page_label}"
        ):

            st.caption(
                f"Chunk ID: {chunk_id or 'Unavailable'}"
            )

            if source.get("document_id"):
                st.caption(
                    f"Document ID: {source['document_id']}"
                )

            if chunk_id is not None:
                matching_chunk = chunks_by_id.get(
                    str(chunk_id)
                )
            else:
                matching_chunk = None

            if matching_chunk:
                content = matching_chunk.get("content", "")
            else:
                content = (
                    source.get("content")
                    or source.get("text")
                    or ""
                )

            if content:
                st.markdown("**Supporting passage**")
                st.write(content)
            else:
                st.caption(
                    "Supporting passage content was not stored "
                    "in this result record."
                )


def display_retrieved_chunks(
    retrieved_chunks: Any,
) -> None:
    """Display retrieved evidence from a question."""

    if not isinstance(retrieved_chunks, list) or not retrieved_chunks:
        st.info("No retrieved chunks were stored for this question.")
        return

    st.markdown(
        f"**Retrieved chunks: {len(retrieved_chunks)}**"
    )

    for index, chunk in enumerate(retrieved_chunks, start=1):

        if not isinstance(chunk, dict):
            continue

        filename = chunk.get(
            "source_file",
            "Unknown source",
        )

        with st.expander(
            f"Chunk {index} — {filename}"
        ):

            st.caption(
                f"Chunk ID: {chunk.get('chunk_id', 'N/A')}"
            )

            st.caption(
                f"Document ID: {chunk.get('document_id', 'N/A')}"
            )

            page = chunk.get("page_number")

            if page not in (None, -1):
                st.caption(f"Page: {page}")

            similarity = chunk.get("similarity")

            if isinstance(similarity, (int, float)):
                st.caption(
                    f"Cosine similarity: {similarity:.4f}"
                )

            st.write(
                chunk.get("content", "Content unavailable.")
            )


# --------------------------------------------------
# 6. PAGE HEADER
# --------------------------------------------------

st.title("Question-Level Results")

st.markdown(
    """
    Explore individual evaluation questions, inspect retrieval
    performance, review generated answers, and examine the
    faithfulness judge's claim assessments.
    """
)


# --------------------------------------------------
# 7. SELECT DATA SOURCE
# --------------------------------------------------

available_sources = {}

if BASELINE_PATH.exists():
    available_sources[
        "Original baseline — consistent 50-question run"
    ] = BASELINE_PATH

if CURRENT_PATH.exists():
    available_sources[
        "Latest results — includes targeted regression updates"
    ] = CURRENT_PATH


if not available_sources:

    st.error(
        "No evaluation results were found. "
        "Run the evaluation pipeline first."
    )

    st.stop()


st.sidebar.title("📋 Results Explorer")

selected_source = st.sidebar.selectbox(
    "Evaluation result version",
    options=list(available_sources.keys()),
)

selected_path = available_sources[selected_source]

data = load_results(str(selected_path))
rows = get_result_rows(data)


if data is None or not rows:

    st.error(
        "The selected evaluation report could not be loaded "
        "or contains no question-level results."
    )

    st.stop()


if selected_source.startswith("Latest results"):

    st.warning(
        "This result set includes targeted regression updates. "
        "It is not a uniformly re-evaluated 50-question benchmark."
    )


# --------------------------------------------------
# 8. FILTERS
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.markdown("### Filters")

question_ids = [
    str(row.get("question_id", ""))
    for row in rows
]

answerability_values = sorted({
    str(row.get("answerability", "Unknown"))
    for row in rows
})

status_values = sorted({
    str(row.get("status", "Unknown"))
    for row in rows
})


search_text = st.sidebar.text_input(
    "Search questions",
    placeholder="Enter a question or ID...",
)

selected_answerability = st.sidebar.multiselect(
    "Answerability",
    options=answerability_values,
    default=answerability_values,
)

selected_status = st.sidebar.multiselect(
    "Evaluation status",
    options=status_values,
    default=status_values,
)

only_low_faithfulness = st.sidebar.checkbox(
    "Show low-faithfulness questions only",
    value=False,
)

faithfulness_threshold = st.sidebar.slider(
    "Faithfulness threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.8,
    step=0.05,
)


# --------------------------------------------------
# 9. APPLY FILTERS
# --------------------------------------------------

filtered_rows = []

for row in rows:

    question_id = str(
        row.get("question_id", "")
    )

    question = str(
        row.get("question", "")
    )

    answerability = str(
        row.get("answerability", "Unknown")
    )

    status = str(
        row.get("status", "Unknown")
    )

    if selected_answerability and (
        answerability not in selected_answerability
    ):
        continue

    if selected_status and status not in selected_status:
        continue

    if search_text:

        search_value = (
            question_id + " " + question
        ).lower()

        if search_text.lower() not in search_value:
            continue

    score = row.get("faithfulness_score")

    if only_low_faithfulness:

        if not valid_score(score):
            continue

        if float(score) >= faithfulness_threshold:
            continue

    filtered_rows.append(row)


# --------------------------------------------------
# 10. FILTERED SUMMARY
# --------------------------------------------------

st.subheader("Results Overview")

total_filtered = len(filtered_rows)

successful_filtered = sum(
    row.get("status") == "success"
    for row in filtered_rows
)

failed_filtered = total_filtered - successful_filtered

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Questions Displayed",
        total_filtered,
    )

with col2:
    st.metric(
        "Successful",
        successful_filtered,
    )

with col3:
    st.metric(
        "Failed",
        failed_filtered,
    )


if not filtered_rows:

    st.warning(
        "No questions match your current filters. "
        "Adjust the filters in the sidebar."
    )

    st.stop()


# --------------------------------------------------
# 11. QUESTION RESULTS TABLE
# --------------------------------------------------

st.divider()

st.subheader("Evaluation Results Table")

table_rows = []

for row in filtered_rows:

    table_rows.append({
        "Question ID": row.get("question_id", "N/A"),
        "Question": row.get("question", ""),
        "Answerability": row.get("answerability", "Unknown"),
        "Status": row.get("status", "Unknown"),
        "Document Hit@5": display_score(
            row.get("document_hit")
        ),
        "Document Recall@5": display_score(
            row.get("document_recall")
        ),
        "Chunk Hit@5": display_score(
            row.get("chunk_hit")
        ),
        "Chunk Recall@5": display_score(
            row.get("chunk_recall")
        ),
        "Faithfulness": display_score(
            row.get("faithfulness_score")
        ),
    })


results_df = pd.DataFrame(table_rows)

st.dataframe(
    results_df,
    use_container_width=True,
    hide_index=True,
    height=430,
)


# --------------------------------------------------
# 12. DOWNLOAD FILTERED RESULTS
# --------------------------------------------------

csv_data = results_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download filtered results as CSV",
    data=csv_data,
    file_name="rag_question_level_results.csv",
    mime="text/csv",
)


# --------------------------------------------------
# 13. SELECT A QUESTION
# --------------------------------------------------

st.divider()

st.subheader("Inspect Individual Question")

question_options = [
    str(row.get("question_id", ""))
    for row in filtered_rows
]

question_lookup = {
    str(row.get("question_id", "")): row
    for row in filtered_rows
}


def format_question_option(question_id: str) -> str:

    row = question_lookup[question_id]

    question = str(
        row.get("question", "")
    )

    return f"{question_id}: {question}"


selected_question_id = st.selectbox(
    "Select a question to inspect",
    options=question_options,
    format_func=format_question_option,
)

selected_row = question_lookup[selected_question_id]


# --------------------------------------------------
# 14. QUESTION DETAILS
# --------------------------------------------------

st.markdown("### Question Details")

st.markdown(
    f"**{selected_row.get('question_id', 'N/A')}**"
)

st.write(
    selected_row.get(
        "question",
        "Question text unavailable.",
    )
)

detail_col1, detail_col2, detail_col3 = st.columns(3)

with detail_col1:

    st.metric(
        "Answerability",
        safe_text(
            selected_row.get("answerability")
        ),
    )

with detail_col2:

    st.metric(
        "Evaluation Status",
        safe_text(
            selected_row.get("status")
        ),
    )

with detail_col3:

    st.metric(
        "Faithfulness",
        display_score(
            selected_row.get("faithfulness_score")
        ),
    )


# --------------------------------------------------
# 15. RETRIEVAL METRICS
# --------------------------------------------------

st.markdown("### Retrieval Metrics")

metric_columns = st.columns(4)

retrieval_metrics = [
    ("Document Hit@5", "document_hit"),
    ("Document Recall@5", "document_recall"),
    ("Chunk Hit@5", "chunk_hit"),
    ("Chunk Recall@5", "chunk_recall"),
]

for column, (label, field) in zip(
    metric_columns,
    retrieval_metrics,
):

    with column:
        st.metric(
            label,
            display_score(
                selected_row.get(field)
            ),
        )


# --------------------------------------------------
# 16. GENERATED ANSWER
# --------------------------------------------------

st.divider()

st.subheader("Generated Answer")

answer = selected_row.get("answer")

if isinstance(answer, str) and answer.strip():

    st.markdown(answer)

else:

    st.info(
        "No generated answer is available for this question."
    )


# --------------------------------------------------
# 17. ERROR DETAILS
# --------------------------------------------------

error = selected_row.get("error")

if error:

    with st.expander("Evaluation Error Details"):

        st.error(safe_text(error))


# --------------------------------------------------
# 18. FAITHFULNESS CLAIM ASSESSMENTS
# --------------------------------------------------

st.divider()

st.subheader("Faithfulness Claim Assessments")

st.caption(
    "The following classifications are produced by the "
    "automated LLM-based faithfulness judge."
)

assessments = get_claim_assessments(selected_row)

if assessments:

    normalized_assessments = []

    for assessment in assessments:

        normalized_assessments.append({
            "Classification": normalize_classification(
                assessment
            ),
            "Claim": assessment.get(
                "claim",
                "Claim unavailable",
            ),
            "Supporting Chunk IDs": ", ".join(
                assessment.get(
                    "supporting_chunk_ids",
                    [],
                )
                if isinstance(
                    assessment.get("supporting_chunk_ids"),
                    list,
                )
                else []
            ),
            "Reason": assessment.get(
                "reason",
                "",
            ),
        })

    claims_df = pd.DataFrame(
        normalized_assessments
    )

    st.dataframe(
        claims_df,
        use_container_width=True,
        hide_index=True,
    )

    # Individual claim explanations.
    for index, assessment in enumerate(
        assessments,
        start=1,
    ):

        classification = normalize_classification(
            assessment
        )

        claim = assessment.get(
            "claim",
            "Claim unavailable",
        )

        with st.expander(
            f"Claim {index} — {classification.title()}"
        ):

            st.markdown("**Claim**")
            st.write(claim)

            st.markdown("**Judge explanation**")
            st.write(
                assessment.get(
                    "reason",
                    "No reason provided.",
                )
            )

            chunk_ids = assessment.get(
                "supporting_chunk_ids",
                [],
            )

            if chunk_ids:
                st.markdown("**Supporting chunk IDs**")
                st.write(", ".join(chunk_ids))

else:

    st.info(
        "No detailed claim assessments were recorded for this question."
    )


# --------------------------------------------------
# 19. CLAIM SUMMARY
# --------------------------------------------------

supported_claims = selected_row.get(
    "supported_claims",
    [],
)

unsupported_claims = selected_row.get(
    "unsupported_claims",
    [],
)

unverifiable_claims = selected_row.get(
    "unverifiable_claims",
    [],
)

claim_col1, claim_col2, claim_col3 = st.columns(3)

with claim_col1:
    st.metric(
        "Supported Claims",
        len(supported_claims or []),
    )

with claim_col2:
    st.metric(
        "Contradicted / Unsupported Claims",
        len(unsupported_claims or []),
    )

with claim_col3:
    st.metric(
        "Unverifiable Claims",
        len(unverifiable_claims or []),
    )


faithfulness_reason = selected_row.get(
    "faithfulness_reason"
)

if faithfulness_reason:

    with st.expander("Overall Judge Explanation"):
        st.write(faithfulness_reason)


# --------------------------------------------------
# 20. SOURCE CITATIONS
# --------------------------------------------------

st.divider()

st.subheader("Source Evidence")

sources = selected_row.get("sources", [])

retrieved_chunks = selected_row.get(
    "retrieved_chunks",
    [],
)

display_sources(
    sources,
    retrieved_chunks,
)


# --------------------------------------------------
# 21. RETRIEVED CHUNKS
# --------------------------------------------------

with st.expander("Inspect All Retrieved Chunks"):

    display_retrieved_chunks(
        retrieved_chunks
    )


# --------------------------------------------------
# 22. MODEL INFORMATION
# --------------------------------------------------

model_col1, model_col2 = st.columns(2)

with model_col1:

    generation_model = selected_row.get(
        "model",
        "Not recorded",
    )

    st.caption(
        f"Generation model: {generation_model}"
    )

with model_col2:

    judge_model = selected_row.get(
        "judge_model",
        "Not recorded",
    )

    st.caption(
        f"Faithfulness judge model: {judge_model}"
    )


# --------------------------------------------------
# 23. DATA SOURCE INFORMATION
# --------------------------------------------------

with st.expander("Evaluation Data Source"):

    st.caption(
        "Loaded JSON report:"
    )

    st.code(
        str(selected_path),
        language="text",
    )

    st.caption(
        "This page reads saved evaluation records. "
        "It does not run retrieval, regenerate answers, "
        "or call external model APIs."
    )


# --------------------------------------------------
# 24. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Answer Quality Lab | Question-Level Results"
)
