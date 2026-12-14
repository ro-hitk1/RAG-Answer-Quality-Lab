
"""Evaluation runner interface for the RAG Answer Quality Lab."""

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation_results"
    / "full_run_50q"
)

RESULTS_PATH = OUTPUT_DIR / "results.json"

TOTAL_QUESTIONS = 50

RUNNER_MODULE = "src.evaluation.evaluation_runner"


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Evaluation Runner",
    page_icon="▶️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# 3. RESULT LOADING
# --------------------------------------------------

def load_saved_results() -> dict[str, Any] | None:
    """Load the latest merged evaluation report."""

    if not RESULTS_PATH.exists():
        return None

    try:
        with RESULTS_PATH.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        return data if isinstance(data, dict) else None

    except (OSError, json.JSONDecodeError):
        return None


def get_summary(
    data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract the aggregate summary."""

    if not isinstance(data, dict):
        return {}

    summary = data.get("summary", {})

    return summary if isinstance(summary, dict) else {}


def format_metric(value: Any) -> str:
    """Format a numeric metric."""

    if isinstance(value, bool):
        return "N/A"

    if isinstance(value, (int, float)):
        return f"{value:.3f}"

    return "N/A"


# --------------------------------------------------
# 4. BUILD EVALUATION COMMAND
# --------------------------------------------------

def build_command(
    top_k: int,
    start_index: int,
    end_index: int,
    regenerate_selected: bool,
) -> list[str]:
    """Build the command using the existing CLI interface."""

    command = [
        sys.executable,
        "-u",
        "-m",
        RUNNER_MODULE,
        "--top-k",
        str(top_k),
        "--start-index",
        str(start_index),
        "--end-index",
        str(end_index),
        "--output-dir",
        str(
            Path("evaluation_results")
            / "full_run_50q"
        ),
    ]

    if regenerate_selected:
        command.append("--regenerate-selected")

    return command


# --------------------------------------------------
# 5. RUN EVALUATION
# --------------------------------------------------

def execute_evaluation(
    command: list[str],
    total_selected: int,
) -> tuple[int, str]:
    """
    Execute the existing evaluation runner.

    Display live terminal output and progress.

    Returns:
        Process return code and captured log.
    """

    captured_lines = []

    progress_bar = st.progress(
        0,
        text="Preparing evaluation...",
    )

    log_placeholder = st.empty()

    completed_questions = 0

    try:

        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        if process.stdout is None:
            raise RuntimeError(
                "Could not read evaluation process output."
            )

        for line in process.stdout:

            line = line.rstrip("\r\n")

            if not line:
                continue

            captured_lines.append(line)

            # Identify question progress lines such as [41/50].
            match = re.match(
                r"^\[(\d+)/(\d+)\]",
                line.strip(),
            )

            if match:
                completed_questions += 1

                current_progress = min(
                    completed_questions / total_selected,
                    1.0,
                )

                progress_bar.progress(
                    current_progress,
                    text=(
                        f"Processing questions: "
                        f"{completed_questions}/{total_selected}"
                    ),
                )

            # Keep the latest log visible.
            log_text = "\n".join(
                captured_lines[-100:]
            )

            log_placeholder.code(
                log_text,
                language="text",
            )

        return_code = process.wait()

        if return_code == 0:

            progress_bar.progress(
                1.0,
                text="Evaluation process completed.",
            )

        else:

            progress_bar.empty()

        return return_code, "\n".join(captured_lines)

    except Exception:

        progress_bar.empty()
        raise


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("▶️ Evaluation Runner")

    st.caption(
        "Execute retrieval and faithfulness evaluations"
    )

    st.divider()

    st.markdown("### Evaluation Configuration")

    st.markdown(
        """
        **Dataset:** 50 questions

        **Maximum retrieval K:** 10

        **Output directory:**

        `evaluation_results/full_run_50q/`
        """
    )

    st.divider()

    st.caption(
        "This page uses the existing Python evaluation runner."
    )

    if st.button(
        "Refresh Saved Results",
        use_container_width=True,
    ):
        st.rerun()


# --------------------------------------------------
# 7. PAGE HEADER
# --------------------------------------------------

st.title("Evaluation Runner")

st.markdown(
    """
    Execute the RAG evaluation pipeline over the question dataset.

    Configure retrieval parameters, choose a full or selective
    evaluation, and inspect execution logs and generated reports.
    """
)

st.info(
    """
    Evaluations may call Gemini and Groq APIs and consume API quota.
    Existing successful results are preserved unless regeneration
    is explicitly enabled.
    """
)


# --------------------------------------------------
# 8. CURRENT SAVED RESULTS
# --------------------------------------------------

st.subheader("Current Evaluation Results")

saved_data = load_saved_results()
saved_summary = get_summary(saved_data)

if saved_data is not None and saved_summary:

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Questions",
            saved_summary.get("total_questions", 0),
        )

    with col2:
        st.metric(
            "Successful",
            saved_summary.get("successful_questions", 0),
        )

    with col3:
        st.metric(
            "Failed",
            saved_summary.get("failed_questions", 0),
        )

    metrics_col1, metrics_col2 = st.columns(2)

    with metrics_col1:
        st.metric(
            "Document Hit Rate@5",
            format_metric(
                saved_summary.get("document_hit_rate_at_k")
            ),
        )

    with metrics_col2:
        st.metric(
            "Mean Faithfulness",
            format_metric(
                saved_summary.get("mean_faithfulness")
            ),
        )

    modified_time = datetime.fromtimestamp(
        RESULTS_PATH.stat().st_mtime
    )

    st.caption(
        f"Last report modification: "
        f"{modified_time.strftime('%d %b %Y, %I:%M:%S %p')}"
    )

else:

    st.warning(
        "No saved evaluation report was found. "
        "Run an evaluation to generate the reports."
    )


st.divider()


# --------------------------------------------------
# 9. EVALUATION CONFIGURATION FORM
# --------------------------------------------------

st.subheader("Configure Evaluation")

with st.form("evaluation_configuration"):

    evaluation_mode = st.radio(
        "Evaluation Mode",
        options=[
            "Full evaluation — all 50 questions",
            "Selective evaluation — custom question range",
        ],
        index=0,
    )

    top_k = st.slider(
        "Retrieval cutoff (K)",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
        help="Number of retrieved chunks for each question.",
    )

    if evaluation_mode.startswith("Selective"):

        range_col1, range_col2 = st.columns(2)

        with range_col1:

            start_index = st.number_input(
                "Start question index",
                min_value=1,
                max_value=TOTAL_QUESTIONS,
                value=41,
                step=1,
            )

        with range_col2:

            end_index = st.number_input(
                "End question index",
                min_value=1,
                max_value=TOTAL_QUESTIONS,
                value=50,
                step=1,
            )

    else:

        start_index = 1
        end_index = TOTAL_QUESTIONS

        st.caption(
            "All 50 questions will be selected."
        )

    st.divider()

    regenerate_selected = st.checkbox(
        "Regenerate already-successful questions in the selected range",
        value=False,
        help=(
            "When enabled, selected successful questions will be "
            "processed again. Their existing retrieved chunks "
            "will be reused when available, but new answer-generation "
            "and judge API calls will be made."
        ),
    )

    st.warning(
        """
        **API usage notice**

        Regenerating successful questions requires answer-generation
        and faithfulness-judging calls. Running questions that have
        not completed successfully may also make API calls.

        Without regeneration, the runner preserves existing successful
        results according to its current skip logic.
        """
    )

    confirm_execution = st.checkbox(
        "I understand that this evaluation may consume Gemini and Groq API quota.",
        value=False,
    )

    submitted = st.form_submit_button(
        "Start Evaluation",
        type="primary",
        use_container_width=True,
    )


# --------------------------------------------------
# 10. VALIDATE AND EXECUTE
# --------------------------------------------------

if submitted:

    if not confirm_execution:

        st.error(
            "Please acknowledge the API usage notice before starting."
        )

    elif start_index > end_index:

        st.error(
            "The end question index must be greater than "
            "or equal to the start index."
        )

    else:

        selected_count = (
            int(end_index) - int(start_index) + 1
        )

        command = build_command(
            top_k=int(top_k),
            start_index=int(start_index),
            end_index=int(end_index),
            regenerate_selected=regenerate_selected,
        )

        st.divider()

        st.subheader("Evaluation Execution")

        st.markdown(
            f"""
            **Selected questions:** {start_index}–{end_index}

            **Number of selected questions:** {selected_count}

            **Retrieval cutoff:** K = {top_k}

            **Regenerate successful questions:** 
            {"Yes" if regenerate_selected else "No"}
            """
        )

        with st.expander(
            "View execution command",
            expanded=False,
        ):

            st.code(
                subprocess.list2cmdline(command),
                language="powershell",
            )

        try:

            with st.status(
                "Evaluation is running...",
                expanded=True,
            ) as status:

                return_code, execution_log = execute_evaluation(
                    command=command,
                    total_selected=selected_count,
                )

                if return_code == 0:

                    status.update(
                        label="Evaluation completed successfully.",
                        state="complete",
                        expanded=False,
                    )

                else:

                    status.update(
                        label="Evaluation finished with errors.",
                        state="error",
                        expanded=True,
                    )

            if return_code == 0:

                st.success(
                    "The evaluation runner completed successfully."
                )

                # Load the freshly generated merged report.
                updated_data = load_saved_results()
                updated_summary = get_summary(updated_data)

                if updated_summary:

                    st.subheader("Updated Evaluation Summary")

                    result_col1, result_col2, result_col3 = (
                        st.columns(3)
                    )

                    with result_col1:
                        st.metric(
                            "Total Questions",
                            updated_summary.get(
                                "total_questions",
                                0,
                            ),
                        )

                    with result_col2:
                        st.metric(
                            "Successful",
                            updated_summary.get(
                                "successful_questions",
                                0,
                            ),
                        )

                    with result_col3:
                        st.metric(
                            "Failed",
                            updated_summary.get(
                                "failed_questions",
                                0,
                            ),
                        )

                    st.caption(
                        "Merged evaluation reports have been refreshed."
                    )

                else:

                    st.warning(
                        "The process completed, but the updated "
                        "results.json could not be loaded."
                    )

            else:

                st.error(
                    f"The evaluation runner exited with code "
                    f"{return_code}. Inspect the execution log above."
                )

                # Show the final portion of the error output.
                with st.expander(
                    "Final execution output",
                    expanded=True,
                ):

                    st.code(
                        execution_log[-8000:],
                        language="text",
                    )

        except FileNotFoundError:

            st.error(
                "Python could not be started. Verify that the "
                "current Python environment is active."
            )

        except Exception as error:

            st.error(
                f"Evaluation execution error: "
                f"{type(error).__name__}: {error}"
            )


# --------------------------------------------------
# 11. GENERATED REPORTS
# --------------------------------------------------

st.divider()

st.subheader("Generated Evaluation Reports")

expected_reports = [
    ("results.json", OUTPUT_DIR / "results.json"),
    ("results.csv", OUTPUT_DIR / "results.csv"),
    ("results_summary.md", OUTPUT_DIR / "results_summary.md"),
    ("results_checkpoint.json", OUTPUT_DIR / "results_checkpoint.json"),
]

for filename, filepath in expected_reports:

    col1, col2 = st.columns([3, 1])

    with col1:
        st.write(filename)

    with col2:

        if filepath.exists():
            st.success("Available")
        else:
            st.caption("Not available")


st.caption(
    f"Report directory: {OUTPUT_DIR}"
)


# --------------------------------------------------
# 12. EXECUTION GUIDANCE
# --------------------------------------------------

with st.expander("How evaluation execution works"):

    st.markdown(
        """
        **Full evaluation**

        Selects all 50 questions. Existing successful results
        are preserved unless regeneration is enabled.

        **Selective evaluation**

        Runs only the specified question index range.
        Questions outside this range remain in the merged results.

        **Regenerate selected answers**

        Reprocesses successful questions inside the selected
        range and regenerates their answers. Previously retrieved
        chunks are reused when the runner supports their reuse.

        **Report generation**

        The evaluation runner updates the merged JSON, CSV,
        and Markdown reports after processing.

        **API usage**

        Actual API calls depend on whether questions need
        processing and whether regeneration is enabled.
        """
    )


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Answer Quality Lab | Evaluation Runner"
)
