
"""Home page for the RAG Answer Quality Lab."""

import sys
from pathlib import Path

import streamlit as st


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RAG Answer Quality Lab",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: 750;
            margin-bottom: 0.2rem;
        }

        .sub-header {
            color: #8b949e;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }

        .section-gap {
            margin-top: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("📚 RAG Quality Lab")

    st.caption("Retrieval-Augmented Generation Evaluation")

    st.divider()

    st.markdown("### Project Navigation")

    st.markdown(
        """
        - 🏠 Home
        - 💬 Ask HR Policies
        - 📊 Evaluation Dashboard
        - ▶️ Evaluation Runner
        - 📋 Question-Level Results
        - 🔍 Failure Analysis
        """
    )

    st.divider()

    st.markdown("### Technology Stack")

    st.markdown(
        """
        - Python
        - Gemini Embeddings
        - ChromaDB
        - Groq LLM
        - Streamlit
        """
    )


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

st.markdown(
    '<div class="main-header">RAG Answer Quality Lab</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sub-header">
        An evaluation-focused Retrieval-Augmented Generation system
        for evidence-grounded HR policy question answering.
    </div>
    """,
    unsafe_allow_html=True,
)


st.info(
    """
    This project demonstrates how a RAG system retrieves relevant
    policy evidence, generates source-grounded answers, and evaluates
    retrieval quality and answer faithfulness.
    """
)


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Policy Documents",
        value="20",
    )

with col2:
    st.metric(
        label="Evaluation Questions",
        value="50",
    )

with col3:
    st.metric(
        label="Retrieval Cutoff",
        value="Top 5",
    )


st.divider()


# --------------------------------------------------
# BASELINE RESULTS
# --------------------------------------------------

st.subheader("Baseline Evaluation Results")

st.caption(
    "Original consistent 50-question evaluation. "
    "Updated targeted regression results are reported separately."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Document Hit Rate@5",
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


st.divider()


# --------------------------------------------------
# SYSTEM ARCHITECTURE
# --------------------------------------------------

st.subheader("System Architecture")

st.markdown(
    """
    The system consists of four main processing stages.
    """
)

architecture_col1, architecture_col2 = st.columns(2)

with architecture_col1:
    st.markdown(
        """
        **1. Document Ingestion**

        - Load PDF and DOCX policy documents.
        - Extract and normalize text.
        - Split documents into chunks.
        - Generate vector embeddings.
        - Store embeddings in ChromaDB.

        **2. Retrieval**

        - Embed the user's question using Gemini.
        - Search the ChromaDB vector collection.
        - Retrieve the most relevant policy chunks.
        """
    )

with architecture_col2:
    st.markdown(
        """
        **3. Answer Generation**

        - Pass retrieved evidence to Groq.
        - Generate structured factual claims.
        - Validate source attribution.
        - Produce evidence-grounded answers.

        **4. Evaluation**

        - Calculate Document Hit@K and Recall@K.
        - Calculate Chunk Hit@K and Recall@K.
        - Evaluate answer faithfulness using an LLM judge.
        - Generate CSV, JSON and Markdown reports.
        """
    )


st.divider()


# --------------------------------------------------
# NAVIGATION GUIDE
# --------------------------------------------------

st.subheader("Explore the Application")

st.markdown(
    """
    Use the pages in the sidebar to explore the project:

    **Ask HR Policies**

    Interact with the RAG system and inspect retrieved evidence
    supporting each answer.

    **Evaluation Dashboard**

    Explore aggregate retrieval and faithfulness metrics.

    **Evaluation Runner**

    Execute full or selective evaluations on the question dataset.

    **Question-Level Results**

    Inspect individual questions, answers, retrieval results,
    and faithfulness assessments.

    **Failure Analysis**

    Understand the observed limitations, failed cases,
    improvements, and remaining challenges.
    """
)


st.divider()

