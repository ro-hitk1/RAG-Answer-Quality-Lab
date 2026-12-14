
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq


# ---------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.retriever import retrieve


load_dotenv(PROJECT_ROOT / ".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

DEFAULT_TOP_K = 5
MAX_COMPLETION_TOKENS = 2400

if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY is missing. Add it to the project's .env file."
    )

client = Groq(api_key=GROQ_API_KEY)


# ---------------------------------------------------------------------
# Source preparation
# ---------------------------------------------------------------------

def format_context(
    retrieved_chunks: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """
    Assign temporary display labels to retrieved chunks.

    Stable identity is retained separately through document_id and
    chunk_id. C1, C2, etc. are only labels for this answer.
    """

    context_parts = []
    sources = []
    seen_stable_keys = set()

    for index, chunk in enumerate(retrieved_chunks, start=1):
        document_id = chunk.get("document_id")
        chunk_id = chunk.get("chunk_id")
        source_file = chunk.get("source_file") or "Unknown source"

        if not document_id or not chunk_id:
            raise ValueError(
                "A retrieved chunk is missing document_id or chunk_id. "
                "Stable source attribution cannot be guaranteed."
            )

        stable_source_key = f"{document_id}::{chunk_id}"

        if stable_source_key in seen_stable_keys:
            raise ValueError(
                f"Duplicate retrieved source: {stable_source_key}"
            )

        seen_stable_keys.add(stable_source_key)

        source_id = f"C{index}"

        source = {
            "source_id": source_id,
            "stable_source_key": stable_source_key,
            "document_id": str(document_id),
            "chunk_id": str(chunk_id),
            "source_file": source_file,
            "file_type": chunk.get("file_type"),
            "page_number": chunk.get("page_number"),
            "chunk_index": chunk.get("chunk_index"),
            "similarity": chunk.get("similarity"),
        }

        sources.append(source)

        page = chunk.get("page_number")

        page_text = (
            f", page {page}"
            if page not in (None, -1)
            else ""
        )

        context_parts.append(
            f"[{source_id}]\n"
            f"Document filename: {source_file}\n"
            f"Stable document ID: {document_id}\n"
            f"Stable chunk ID: {chunk_id}\n"
            f"Page: {page if page not in (None, -1) else 'Not available'}\n"
            f"Content:\n{chunk.get('content', '')}"
        )

    return "\n\n---\n\n".join(context_parts), sources


# ---------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------

def build_response_schema(valid_source_ids: list[str]) -> dict:
    """
    Build a strict JSON schema whose source IDs are restricted to
    the chunks retrieved for this question.
    """

    if not valid_source_ids:
        raise ValueError(
            "Cannot build a response schema without source IDs."
        )

    return {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {
                            "type": "string"
                        },
                        "source_ids": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": valid_source_ids
                            }
                        }
                    },
                    "required": ["claim", "source_ids"],
                    "additionalProperties": False
                }
            },
            "limitations": {
                "type": "array",
                "items": {
                    "type": "string"
                }
            }
        },
        "required": ["claims", "limitations"],
        "additionalProperties": False
    }


# ---------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------


def build_messages(
    question: str,
    context: str
) -> list[dict[str, str]]:

    system_prompt = """
You are an evidence-grounded HR policy question-answering assistant.

Answer the user's question using ONLY the retrieved context.
Do not use outside knowledge to fill factual gaps.

EVIDENCE AND SOURCE-SEPARATION RULES:

1. Every factual policy claim must be supported by the supplied context.
2. Attach the source ID or IDs that directly support each claim.
3. Treat each source document as an independent policy source unless
   the documents explicitly establish that they belong to the same
   organization.
4. Never assume that documents belong to the same employer.
5. Never combine provisions from different organizations into one
   unified company policy.
6. Each individual claim must cite chunks from only ONE document_id.
7. Preserve important conditions, exceptions, eligibility rules,
   dates, quantities, and qualifications.
8. If a source is a template, identify it as a template in the
   answer's source attribution. Do not present it as confirmed
   policy of the user's employer.
9. If sources conflict, explain the conflict and identify the
   documents involved.
10. Distinguish statutory information from employer-specific policy.
11. Do not invent policy rules or use outside knowledge.
12. If the context does not answer the question, return no claims
    and explain the evidence gap in limitations.
13. Similarity scores are retrieval metadata, not proof.
14. Keep claims concise and independently supportable.
15. Do not include citation markers or document filenames in claim
    text. Python will add source attribution separately.

ABSTENTION RULES:

16. Never invent employee-specific information, including personal
    PTO balances, salary, benefits enrollment, or employment status.
17. Distinguish general policy provisions from individual employee
    records.
18. If the question requires an individual record that is not
    established by the retrieved evidence, return an empty claims
    array.
19. Explain precisely which requested information is unavailable.
20. Recommend checking an authorized HR record or contacting HR
    when individual employee information is required.
21. Treat this next-step recommendation as operational guidance,
    not as a factual claim that the retrieved documents establish
    the existence of a particular HR system or procedure.
22. Do not estimate, calculate, or infer missing personal records
    from general policy provisions.

RELEVANCE RULES:

23. Prioritize provisions that directly answer the question.
24. For employee leave questions, prioritize leave categories,
    entitlements, accrual, eligibility, paid versus unpaid leave,
    and relevant restrictions.
25. Do not include unrelated employment conditions.
26. If multiple documents contain relevant provisions, report them
    separately and identify their sources through source IDs.

Return only the requested structured data.
"""

    user_prompt = f"""
USER QUESTION:
{question}

RETRIEVED POLICY CONTEXT:
{context}

Answer the specific question concisely.

For every factual claim:
- Use only directly relevant evidence.
- Cite supporting source IDs.
- Do not combine different document IDs in one claim.
- Preserve important conditions and qualifications.

If evidence is insufficient:
- Return an empty claims array when no factual answer is supported.
- Explain the evidence gap in limitations.
- If individual employee records are required, recommend an
  authorized HR record lookup or contacting HR.
- Do not invent an insurer, premium, PTO balance, or other missing
  information.

If a document contains a placeholder, explicitly identify it as
a placeholder rather than treating it as a confirmed policy.

Return only the structured data specified by the response schema.
"""

    return [
        {
            "role": "system",
            "content": system_prompt.strip()
        },
        {
            "role": "user",
            "content": user_prompt.strip()
        }
    ]


# ---------------------------------------------------------------------
# Structured answer validation
# ---------------------------------------------------------------------

def validate_structured_answer(
    data: dict,
    sources_by_id: dict[str, dict[str, Any]]
) -> None:
    """
    Validate JSON structure, citation IDs, and document-level
    source consistency for each claim.
    """

    if not isinstance(data, dict):
        raise ValueError("The model response is not a JSON object.")

    claims = data.get("claims")
    limitations = data.get("limitations")

    if not isinstance(claims, list):
        raise ValueError("'claims' must be a list.")

    if not isinstance(limitations, list):
        raise ValueError("'limitations' must be a list.")

    valid_source_ids = set(sources_by_id.keys())

    for index, item in enumerate(claims, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Claim {index} is not an object.")

        claim = item.get("claim")
        source_ids = item.get("source_ids")

        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(
                f"Claim {index} is empty or invalid."
            )

        if not isinstance(source_ids, list) or not source_ids:
            raise ValueError(
                f"Claim {index} has no supporting source IDs."
            )

        if not all(isinstance(x, str) for x in source_ids):
            raise ValueError(
                f"Claim {index} contains an invalid source ID."
            )

        unknown_ids = set(source_ids) - valid_source_ids

        if unknown_ids:
            raise ValueError(
                f"Claim {index} references unknown source IDs: "
                f"{sorted(unknown_ids)}"
            )

        if len(source_ids) != len(set(source_ids)):
            raise ValueError(
                f"Claim {index} contains duplicate source IDs."
            )

        # A single claim must not merge different source documents.
        document_ids = {
            sources_by_id[source_id]["document_id"]
            for source_id in source_ids
        }

        if len(document_ids) != 1:
            raise ValueError(
                f"Claim {index} cites multiple documents. "
                "Split it into separate document-specific claims."
            )

    for index, limitation in enumerate(limitations, start=1):
        if (
            not isinstance(limitation, str)
            or not limitation.strip()
        ):
            raise ValueError(
                f"Limitation {index} is empty or invalid."
            )


# ---------------------------------------------------------------------
# Answer formatting
# ---------------------------------------------------------------------

def format_answer(
    data: dict,
    sources_by_id: dict[str, dict[str, Any]]
) -> str:
    """
    Add source filenames and citations programmatically.
    """

    answer_parts = []

    for item in data["claims"]:
        source_ids = item["source_ids"]

        cited_sources = [
            sources_by_id[source_id]
            for source_id in source_ids
        ]

        source_file = cited_sources[0]["source_file"]

        citations = " ".join(
            f"[{source_id}]"
            for source_id in source_ids
        )

        answer_parts.append(
            f"According to {source_file}: "
            f"{item['claim'].strip()} {citations}"
        )

    if data["limitations"]:
        answer_parts.append("Limitations:")

        for limitation in data["limitations"]:
            answer_parts.append(f"- {limitation.strip()}")

    if not answer_parts:
        return (
            "I could not find sufficient supporting information "
            "in the retrieved policy documents."
        )

    return "\n\n".join(answer_parts)


# ---------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------

def generate_answer(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    retrieved_chunks_override: list[dict[str, Any]] | None = None
) -> dict:
    """
    Retrieve evidence, generate structured claims, validate source
    attribution, and return the answer with stable source metadata.

    Normal Q&A:
        Retrieves evidence internally using retrieve().

    Evaluation:
        Reuses retrieved_chunks_override supplied by the evaluation
        runner, ensuring answer generation uses the same chunks
        measured by the retrieval evaluator.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a non-empty question.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= 10
    ):
        raise ValueError(
            "top_k must be an integer between 1 and 10."
        )

    # 1. Retrieve evidence or reuse supplied evidence.
    if retrieved_chunks_override is not None:

        if not isinstance(retrieved_chunks_override, list):
            raise TypeError(
                "retrieved_chunks_override must be a list."
            )

        retrieved_chunks = retrieved_chunks_override

    else:

        retrieved_chunks = retrieve(
            question.strip(),
            top_k=top_k
        )

    if not retrieved_chunks:
        return {
            "answer": (
                "I could not find relevant information in the "
                "available policy documents."
            ),
            "sources": [],
            "retrieved_chunks": [],
            "model": GROQ_MODEL,
            "finish_reason": None,
            "usage": None,
        }

    # 2. Prepare context and source mappings.
    context, sources = format_context(retrieved_chunks)

    sources_by_id = {
        source["source_id"]: source
        for source in sources
    }

    valid_source_ids = list(sources_by_id.keys())

    # 3. Construct prompt and schema.
    messages = build_messages(
        question.strip(),
        context
    )

    response_schema = build_response_schema(
        valid_source_ids
    )

    # 4. Call Groq.
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.1,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "hr_policy_answer",
                "strict": True,
                "schema": response_schema,
            },
        },
    )

    if not response.choices:
        raise RuntimeError(
            "Groq returned no completion choices."
        )

    choice = response.choices[0]
    finish_reason = choice.finish_reason
    message_content = choice.message.content

    if finish_reason == "length":
        raise RuntimeError(
            "The generated response was truncated because it reached "
            "the token limit. Increase MAX_COMPLETION_TOKENS and retry."
        )

    if not message_content:
        raise RuntimeError(
            "The model returned an empty response. "
            "The answer has not been accepted."
        )

    # 5. Parse JSON.
    try:
        structured_answer = json.loads(message_content)

    except json.JSONDecodeError as exc:
        raise ValueError(
            "The model response was not valid JSON. "
            "The answer has not been accepted."
        ) from exc

    # 6. Validate citation and document consistency.
    validate_structured_answer(
        structured_answer,
        sources_by_id
    )

    # 7. Format answer and resolve cited sources.
    answer = format_answer(
        structured_answer,
        sources_by_id
    )

    cited_ids = {
        source_id
        for claim in structured_answer["claims"]
        for source_id in claim["source_ids"]
    }

    cited_sources = [
        source
        for source in sources
        if source["source_id"] in cited_ids
    ]

    return {
        "answer": answer,
        "sources": cited_sources,
        "retrieved_chunks": retrieved_chunks,
        "model": GROQ_MODEL,
        "finish_reason": finish_reason,
        "usage": (
            response.usage.model_dump()
            if response.usage is not None
            else None
        ),
    }


# ---------------------------------------------------------------------
# Console display
# ---------------------------------------------------------------------

def display_answer(result: dict) -> None:
    print("\n========== HR POLICY RAG ANSWER ==========\n")
    print(result["answer"])

    print("\n--------------- SOURCES ------------------")

    if result["sources"]:
        for source in result["sources"]:
            page = source.get("page_number")

            page_text = (
                f", page {page}"
                if page not in (None, -1)
                else ""
            )

            print(
                f"[{source['source_id']}] "
                f"{source['source_file']}{page_text}"
            )

            print(
                f"    Document ID: {source['document_id']}"
            )

            print(
                f"    Chunk ID: {source['chunk_id']}"
            )

            print(
                f"    Stable source key: "
                f"{source['stable_source_key']}"
            )

    else:
        print("No supporting sources were cited.")

    print("\n--------------- METADATA -----------------")
    print(f"Model: {result.get('model')}")
    print(f"Finish reason: {result.get('finish_reason')}")
    print(f"Usage: {result.get('usage')}")
    print("==========================================\n")


# ---------------------------------------------------------------------
# Run directly
# ---------------------------------------------------------------------

if __name__ == "__main__":
    print("\n========== HR POLICY RAG SYSTEM ==========\n")

    try:
        question = input(
            "Enter your HR policy question: "
        ).strip()

        result = generate_answer(question)
        display_answer(result)

    except KeyboardInterrupt:
        print("\nOperation cancelled.")

    except Exception as exc:
        print(f"\nERROR: {exc}")
