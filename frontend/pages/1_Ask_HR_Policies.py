
"""Interactive HR policy question-answering page."""

import re
import sys
from pathlib import Path
from typing import Any

import streamlit as st


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Ask HR Policies",
    page_icon="💬",
    layout="wide",
)


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []


# --------------------------------------------------
# 4. ANSWER FORMATTING
# --------------------------------------------------

def format_answer_for_display(answer: str) -> str:
    """
    Remove repeated source-name prefixes from answer paragraphs.

    Preserve citation markers such as [C1], [C2], etc.

    Only the displayed answer is formatted. The original answer
    returned by the backend remains unchanged.
    """

    if not isinstance(answer, str):
        return ""

    formatted = re.sub(
        r"(?im)^[ \t]*According to[ \t]+[^:\r\n]+:[ \t]*",
        "",
        answer,
    )

    # Remove excessive blank lines while preserving paragraph breaks.
    formatted = re.sub(
        r"\n{3,}",
        "\n\n",
        formatted,
    )

    return formatted.strip()


# --------------------------------------------------
# 5. SOURCE DISPLAY
# --------------------------------------------------

def display_sources(
    sources: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
) -> None:
    """Display cited sources and their supporting evidence."""

    if not sources:
        st.info(
            "No supporting source chunks were cited in this answer."
        )
        return

    chunks_by_id = {
        chunk.get("chunk_id"): chunk
        for chunk in retrieved_chunks
        if isinstance(chunk, dict) and chunk.get("chunk_id")
    }

    st.markdown("#### Evidence & Source Citations")

    st.caption(
        "The following documents and retrieved passages "
        "were cited to support the answer."
    )

    for index, source in enumerate(sources, start=1):

        if not isinstance(source, dict):
            continue

        source_id = (
            source.get("source_id")
            or source.get("citation_id")
            or f"C{index}"
        )

        source_file = source.get(
            "source_file",
            "Unknown source",
        )

        chunk_id = source.get("chunk_id")

        page = source.get("page_number")

        if page in (None, -1):
            page_text = "Page unavailable"
        else:
            page_text = f"Page {page}"

        similarity = source.get("similarity")

        title = f"[{source_id}] {source_file} ({page_text})"

        with st.expander(title):

            st.caption(f"Chunk ID: {chunk_id or 'Unavailable'}")

            if source.get("document_id"):
                st.caption(
                    f"Document ID: {source['document_id']}"
                )

            if isinstance(similarity, (int, float)):
                st.caption(
                    f"Cosine similarity: {similarity:.4f}"
                )

            matching_chunk = chunks_by_id.get(chunk_id)

            if matching_chunk:
                evidence = matching_chunk.get("content", "")

            else:
                evidence = (
                    source.get("content")
                    or source.get("text")
                    or ""
                )

            if evidence:
                st.markdown("**Supporting passage**")
                st.write(evidence)
            else:
                st.caption(
                    "The supporting chunk content is not available."
                )


# --------------------------------------------------
# 6. RETRIEVED CHUNKS DISPLAY
# --------------------------------------------------

def display_retrieved_chunks(
    retrieved_chunks: list[dict[str, Any]],
) -> None:
    """Display all retrieved chunks for transparency."""

    if not retrieved_chunks:
        st.info("No retrieved chunks are available.")
        return

    st.markdown(
        f"**Total retrieved chunks: {len(retrieved_chunks)}**"
    )

    for index, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):

        if not isinstance(chunk, dict):
            continue

        source_file = chunk.get(
            "source_file",
            "Unknown source",
        )

        similarity = chunk.get("similarity")

        with st.expander(
            f"Retrieved Chunk {index} — {source_file}"
        ):

            st.caption(
                f"Chunk ID: {chunk.get('chunk_id', 'N/A')}"
            )

            st.caption(
                f"Document ID: {chunk.get('document_id', 'N/A')}"
            )

            st.caption(
                f"File type: {chunk.get('file_type', 'N/A')}"
            )

            page = chunk.get("page_number")

            if page not in (None, -1):
                st.caption(f"Page: {page}")

            if isinstance(similarity, (int, float)):
                st.caption(
                    f"Cosine similarity: {similarity:.4f}"
                )

            st.markdown("**Retrieved passage**")

            st.write(
                chunk.get("content", "Content unavailable.")
            )


# --------------------------------------------------
# 7. CHAT HISTORY DISPLAY
# --------------------------------------------------

def display_history_message(
    message: dict[str, Any],
) -> None:
    """Render a previously submitted chat message."""

    role = message.get("role", "assistant")

    avatar = "👤" if role == "user" else "📚"

    with st.chat_message(role, avatar=avatar):

        if message.get("error"):
            st.error(message.get("content", "An error occurred."))

        elif role == "user":
            st.markdown(message.get("content", ""))

        else:
            st.markdown("#### Answer")

            st.markdown(
                format_answer_for_display(
                    message.get("content", "")
                )
            )

            model = message.get("model")

            if model:
                st.caption(f"Generation model: {model}")

            display_sources(
                message.get("sources", []),
                message.get("retrieved_chunks", []),
            )

            if message.get("show_retrieved"):
                with st.expander(
                    "Inspect all retrieved chunks"
                ):
                    display_retrieved_chunks(
                        message.get("retrieved_chunks", [])
                    )


# --------------------------------------------------
# 8. SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.title("💬 Ask HR Policies")

    st.markdown("### Retrieval Settings")

    top_k = st.slider(
        "Number of retrieved chunks (K)",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
    )

    show_retrieved = st.checkbox(
        "Show all retrieved chunks",
        value=False,
    )

    st.divider()

    if st.button(
        "Clear Conversation",
        use_container_width=True,
    ):
        st.session_state.qa_history = []
        st.rerun()

    st.divider()

    st.caption(
        "Answers are generated using policy evidence retrieved "
        "from the project's ChromaDB collection."
    )


# --------------------------------------------------
# 9. MAIN PAGE HEADER
# --------------------------------------------------

st.title("Ask HR Policy Questions")

st.markdown(
    """
    Ask questions about the policies available in the HR document corpus.

    The system retrieves relevant policy passages and generates
    an answer grounded in the retrieved evidence. Source citations
    and supporting passages are displayed separately.
    """
)

st.info(
    "This is a demonstration over a fixed policy-document corpus. "
    "It does not access individual employee records or live HR systems."
)


# --------------------------------------------------
# 10. DISPLAY EXISTING CHAT HISTORY
# --------------------------------------------------

for history_item in st.session_state.qa_history:
    display_history_message(history_item)


# --------------------------------------------------
# 11. USER QUESTION INPUT
# --------------------------------------------------

question = st.chat_input(
    "Enter your HR policy question..."
)


# --------------------------------------------------
# 12. GENERATE ANSWER
# --------------------------------------------------

if question:

    # Store and display the user question.
    user_message = {
        "role": "user",
        "content": question,
    }

    st.session_state.qa_history.append(user_message)

    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    # Process the question only after submission.
    with st.chat_message("assistant", avatar="📚"):

        with st.spinner(
            "Retrieving policy evidence and generating answer..."
        ):

            try:

                # Import the existing backend function.
                from src.generation.answer_generator import generate_answer

                result = generate_answer(
                    question=question,
                    top_k=top_k,
                )

                if not isinstance(result, dict):
                    raise TypeError(
                        "The answer generator returned an invalid result."
                    )

                answer = result.get("answer")

                if (
                    not isinstance(answer, str)
                    or not answer.strip()
                ):
                    raise ValueError(
                        "The answer generator returned an empty answer."
                    )

                sources = result.get("sources", [])

                retrieved_chunks = result.get(
                    "retrieved_chunks",
                    [],
                )

                if not isinstance(sources, list):
                    sources = []

                if not isinstance(retrieved_chunks, list):
                    retrieved_chunks = []

                # Preserve the original answer in session state.
                assistant_message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "retrieved_chunks": retrieved_chunks,
                    "model": result.get("model"),
                    "show_retrieved": show_retrieved,
                    "error": False,
                }

                st.session_state.qa_history.append(
                    assistant_message
                )

                # Display the cleaned answer.
                st.markdown("#### Answer")

                st.markdown(
                    format_answer_for_display(answer)
                )

                model = result.get("model")

                if model:
                    st.caption(
                        f"Generation model: {model}"
                    )

                # Display citations separately from the answer.
                display_sources(
                    sources,
                    retrieved_chunks,
                )

                # Optionally display every retrieved chunk.
                if show_retrieved:

                    with st.expander(
                        "Inspect all retrieved chunks"
                    ):
                        display_retrieved_chunks(
                            retrieved_chunks
                        )

            except Exception as error:

                error_message = (
                    "The question could not be processed.\n\n"
                    f"Error: {type(error).__name__}: {error}"
                )

                st.error(error_message)

                st.session_state.qa_history.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                    "retrieved_chunks": [],
                    "error": True,
                })
