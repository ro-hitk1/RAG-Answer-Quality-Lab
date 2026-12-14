
"""Failure analysis page for the RAG Answer Quality Lab."""

from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FAILURE_REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "failure_analysis.md"
)


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Failure Analysis",
    page_icon="🔍",
    layout="wide",
)


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🔍 Failure Analysis")

    st.caption(
        "Evaluation findings, limitations and improvements"
    )

    st.divider()

    st.markdown("### Analysis Scope")

    st.markdown(
        """
        - Original evaluation: 50 questions
        - Retrieval cutoff: K = 5
        - Document corpus: 20 HR policy files
        - Targeted regression cases: 3
        """
    )

    st.divider()

    st.caption(
        "This page reads the saved Markdown report. "
        "It does not execute model API calls."
    )


# --------------------------------------------------
# 4. PAGE HEADER
# --------------------------------------------------

st.title("Failure Analysis")

st.markdown(
    """
    Examine the observed limitations of the RAG system,
    understand why certain cases performed poorly, and review
    the improvements implemented through targeted regression testing.
    """
)


# --------------------------------------------------
# 5. BASELINE PERFORMANCE
# --------------------------------------------------

st.subheader("Original Evaluation Baseline")

st.caption(
    "These metrics are from the original, consistent "
    "50-question evaluation."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Document Hit@5",
        "1.000",
    )

with col2:
    st.metric(
        "Chunk Recall@5",
        "0.760",
    )

with col3:
    st.metric(
        "Mean Faithfulness",
        "0.883",
    )


# --------------------------------------------------
# 6. OBSERVED FAILURE CATEGORIES
# --------------------------------------------------

st.divider()

st.subheader("Key Failure Categories")

failure_col1, failure_col2 = st.columns(2)

with failure_col1:

    with st.container(border=True):

        st.markdown("### 1. Chunk Retrieval Misses")

        st.metric(
            "Questions with zero Chunk Hit@5",
            "6 / 48",
        )

        st.markdown(
            """
            The correct document was retrieved, but the expected
            passage was not found in the top five chunks for
            six scored questions.
            """
        )

        st.caption(
            "Examples: Q003, Q023, Q028, Q037, Q039 and Q046."
        )


    with st.container(border=True):

        st.markdown("### 2. Weak Answer Faithfulness")

        st.markdown(
            """
            Some generated answers contained claims that were
            not adequately supported by the retrieved evidence.
            This was particularly visible in Q020–Q023 and Q028.
            """
        )

        st.caption(
            "Q028 received an original faithfulness score of 0.000."
        )


with failure_col2:

    with st.container(border=True):

        st.markdown("### 3. Unanswerable Questions")

        st.markdown(
            """
            General HR policy documents cannot establish
            individual employee information such as a personal
            accrued PTO balance.
            """
        )

        st.caption(
            "Examples: Q041 and Q050."
        )


    with st.container(border=True):

        st.markdown("### 4. Automated Judge Limitations")

        st.markdown(
            """
            The LLM judge sometimes struggled to distinguish
            unverifiable factual claims from operational
            recommendations and claims about missing information.
            """
        )

        st.caption(
            "Q050 exposed this limitation during regression testing."
        )


# --------------------------------------------------
# 7. RETRIEVAL FAILURE EXAMPLES
# --------------------------------------------------

st.divider()

st.subheader("Questions with Missed Expected Chunks")

missed_chunks = pd.DataFrame([
    {
        "Question ID": "Q003",
        "Document Hit@5": 1.0,
        "Chunk Hit@5": 0.0,
        "Original Faithfulness": 0.667,
    },
    {
        "Question ID": "Q023",
        "Document Hit@5": 1.0,
        "Chunk Hit@5": 0.0,
        "Original Faithfulness": 0.500,
    },
    {
        "Question ID": "Q028",
        "Document Hit@5": 1.0,
        "Chunk Hit@5": 0.0,
        "Original Faithfulness": 0.000,
    },
    {
        "Question ID": "Q037",
        "Document Hit@5": 1.0,
        "Chunk Hit@5": 0.0,
        "Original Faithfulness": 0.857,
    },
    {
        "Question ID": "Q039",
        "Document Hit@5": 1.0,
        "Chunk Hit@5": 0.0,
        "Original Faithfulness": 0.857,
    },
    {
        "Question ID": "Q046",
        "Document Hit@5": 1.0,
        "Chunk Hit@5": 0.0,
        "Original Faithfulness": 1.000,
    },
])

st.dataframe(
    missed_chunks,
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "These results demonstrate that document-level retrieval "
    "success does not guarantee precise chunk-level retrieval."
)


# --------------------------------------------------
# 8. TARGETED REGRESSION TESTING
# --------------------------------------------------

st.divider()

st.subheader("Targeted Regression Testing")

st.markdown(
    """
    Three initially weak questions were selected for regression
    testing after revising the answer-generation instructions
    and faithfulness judge.

    Previously retrieved chunks were reused to isolate changes
    in answer generation and judging behavior.
    """
)

regression_data = pd.DataFrame([
    {
        "Question ID": "Q041",
        "Description": "Individual accrued PTO balance",
        "Original Score": 0.333,
        "Updated Score": 1.000,
    },
    {
        "Question ID": "Q045",
        "Description": "Health insurer and employee premium",
        "Original Score": 0.000,
        "Updated Score": 1.000,
    },
    {
        "Question ID": "Q050",
        "Description": "Employee's remaining PTO",
        "Original Score": 0.500,
        "Updated Score": 0.667,
    },
])

st.dataframe(
    regression_data,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Original Score": st.column_config.ProgressColumn(
            "Original Score",
            min_value=0,
            max_value=1,
            format="%.3f",
        ),
        "Updated Score": st.column_config.ProgressColumn(
            "Updated Score",
            min_value=0,
            max_value=1,
            format="%.3f",
        ),
    },
)

chart_data = regression_data.melt(
    id_vars=["Question ID"],
    var_name="Evaluation",
    value_name="Faithfulness",
)

st.markdown("#### Regression Score Comparison")

chart_spec = {
    "mark": {"type": "bar"},
    "encoding": {
        "x": {
            "field": "Question ID",
            "type": "nominal",
            "axis": {"title": "Question"},
        },
        "xOffset": {
            "field": "Evaluation",
        },
        "y": {
            "field": "Faithfulness",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "axis": {"title": "Faithfulness Score"},
        },
        "color": {
            "field": "Evaluation",
            "type": "nominal",
            "legend": {"title": "Evaluation"},
        },
        "tooltip": [
            {"field": "Question ID"},
            {"field": "Evaluation"},
            {"field": "Faithfulness", "format": ".3f"},
        ],
    },
}

st.vega_lite_chart(
    chart_data,
    chart_spec,
    use_container_width=True,
)

st.info(
    """
    The regression scores are targeted experimental results.
    They are not a consistently re-evaluated 50-question benchmark.
    """
)


# --------------------------------------------------
# 9. KEY IMPROVEMENTS
# --------------------------------------------------

st.divider()

st.subheader("Improvements Implemented")

improvement_col1, improvement_col2 = st.columns(2)

with improvement_col1:

    st.markdown("**Answer Generation**")

    st.markdown(
        """
        - Strengthened evidence-grounding instructions.
        - Improved separation of independent policy sources.
        - Added clearer abstention guidance.
        - Improved handling of document placeholders.
        - Prevented inference of missing individual information.
        """
    )

with improvement_col2:

    st.markdown("**Faithfulness Evaluation**")

    st.markdown(
        """
        - Added supported claim classification.
        - Added contradicted claim classification.
        - Added unverifiable claim classification.
        - Improved treatment of negative evidence.
        - Preserved conservative faithfulness scoring.
        """
    )


# --------------------------------------------------
# 10. REMAINING LIMITATIONS
# --------------------------------------------------

st.divider()

st.subheader("Remaining Limitations and Future Work")

st.markdown(
    """
    **1. Improve chunk-level retrieval**

    Experiment with different chunk sizes, overlap settings,
    and retrieval strategies to improve passage-level coverage.

    **2. Improve answer completeness**

    Ensure that answers include all relevant qualifications,
    template context, and available next steps while remaining
    grounded in retrieved evidence.

    **3. Strengthen abstention behavior**

    Evaluate additional unanswerable questions to verify
    that the system does not fabricate employee-specific information.

    **4. Improve judge reliability**

    Compare automated claim assessments against manually
    reviewed examples, especially for missing information
    and operational recommendations.

    **5. Establish a consistent final benchmark**

    Evaluate all 50 questions using one consistent answer-generation
    and judge configuration before publishing an updated aggregate score.
    """
)


# --------------------------------------------------
# 11. COMPLETE FAILURE ANALYSIS REPORT
# --------------------------------------------------

st.divider()

st.subheader("Full Failure Analysis Report")

if FAILURE_REPORT_PATH.exists():

    try:

        report_text = FAILURE_REPORT_PATH.read_text(
            encoding="utf-8"
        )

        if report_text.strip():

            with st.expander(
                "Read the complete failure_analysis.md",
                expanded=False,
            ):

                st.markdown(
                    report_text,
                    unsafe_allow_html=False,
                )

            st.download_button(
                label="Download Failure Analysis Report",
                data=report_text,
                file_name="failure_analysis.md",
                mime="text/markdown",
            )

        else:

            st.warning(
                "The failure_analysis.md file exists but is empty."
            )

    except OSError as error:

        st.error(
            f"Could not read the failure analysis report: {error}"
        )

else:

    st.warning(
        "The report file was not found at "
        "`reports/failure_analysis.md`. "
        "Check that the file has been saved in the reports directory."
    )


# --------------------------------------------------
# 12. INTERPRETATION NOTE
# --------------------------------------------------

with st.expander("Important Evaluation Interpretation"):

    st.markdown(
        """
        The original mean faithfulness score of 0.883 is the
        consistent 50-question baseline.

        The targeted regression results for Q041, Q045, and Q050
        were generated using updated answer-generation and
        faithfulness-judging instructions.

        The updated scores should be reported separately because
        the other 47 questions were not reevaluated under the
        same configuration.

        An automated faithfulness score is an estimate of
        evidence support. It does not establish answer completeness,
        legal correctness, or real-world policy validity.
        """
    )


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Answer Quality Lab | Failure Analysis"
)
