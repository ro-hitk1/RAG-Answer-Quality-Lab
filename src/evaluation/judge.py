
"""LLM-as-a-judge evaluation of answer faithfulness using Groq."""

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_JUDGE_MODEL = "openai/gpt-oss-120b"


JUDGE_SYSTEM_PROMPT = """
You are a strict evaluator of answer faithfulness for a
retrieval-augmented question-answering system.

Evaluate only factual claims made in the answer, using only the
retrieved evidence supplied with the question.

Classify every factual claim into exactly one category:

1. supported:
   Retrieved evidence directly supports the claim.

2. contradicted:
   Retrieved evidence directly conflicts with the claim.

3. unverifiable:
   Retrieved evidence neither establishes nor contradicts the claim.

Rules:

1. Do not use outside knowledge or assumptions.
2. A citation alone does not prove that a claim is supported.
3. Mark a claim supported only when retrieved evidence directly
   supports it.
4. For supported claims, identify the exact retrieved chunk IDs.
5. For contradicted claims, identify the chunks that directly
   contradict the claim.
6. For unverifiable claims, use an empty supporting_chunk_ids list.
7. Never invent chunk IDs.
8. Do not confuse answer completeness with faithfulness.
9. A clear abstention without unsupported factual claims is faithful.
10. Include every substantive factual claim separately.
11. Do not mark a claim supported merely because it sounds plausible.
12. Do not mark a claim contradicted merely because evidence is absent.
13. Absence of information in retrieved chunks does not prove that
    information is absent from the entire corpus.
14. Distinguish general policy information from individual employee
    records.
15. A recommendation to consult HR or an authorized HR record is
    operational guidance, not proof that a specific HR system exists.
16. A document placeholder must not be treated as a confirmed policy.
17. Do not penalize a clear abstention for not answering a question
    that the retrieved evidence cannot answer.

For questions about missing information:

- "The retrieved evidence does not establish the employee's PTO
  balance" may be supported if it accurately describes the supplied
  evidence and its scope.
- "The entire corpus contains no PTO record" is unverifiable unless
  the supplied evidence establishes that broader claim.
- "The insurer is Company X" is contradicted only if the evidence
  directly establishes a different insurer. Otherwise it is
  unverifiable.

If the answer contains no substantive factual claims and clearly
abstains, return an empty claim_assessments list and set
is_clear_abstention to true.

If there are no factual claims but the answer is not a clear
abstention, set is_clear_abstention to false.

Return only the exact JSON structure required by the supplied schema.
""".strip()


JUDGE_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "claim_assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "classification": {
                        "type": "string",
                        "enum": [
                            "supported",
                            "contradicted",
                            "unverifiable"
                        ]
                    },
                    "supporting_chunk_ids": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "reason": {"type": "string"}
                },
                "required": [
                    "claim",
                    "classification",
                    "supporting_chunk_ids",
                    "reason"
                ],
                "additionalProperties": False
            }
        },
        "is_clear_abstention": {"type": "boolean"},
        "reason": {"type": "string"}
    },
    "required": [
        "claim_assessments",
        "is_clear_abstention",
        "reason"
    ],
    "additionalProperties": False
}


def _prepare_evidence(
    retrieved_chunks: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], set[str]]:

    if not isinstance(retrieved_chunks, list):
        raise TypeError("retrieved_chunks must be a list.")

    evidence = []
    valid_chunk_ids = set()

    for index, chunk in enumerate(retrieved_chunks):

        if not isinstance(chunk, dict):
            raise TypeError(
                f"retrieved_chunks[{index}] must be a dictionary."
            )

        chunk_id = chunk.get("chunk_id")
        content = chunk.get("content")

        if chunk_id is None or not str(chunk_id).strip():
            raise ValueError(
                f"retrieved_chunks[{index}] is missing chunk_id."
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"retrieved_chunks[{index}] has invalid content."
            )

        chunk_id = str(chunk_id).strip()

        if chunk_id in valid_chunk_ids:
            raise ValueError(
                f"Duplicate retrieved chunk ID: {chunk_id}"
            )

        valid_chunk_ids.add(chunk_id)

        evidence.append({
            "chunk_id": chunk_id,
            "document_id": (
                str(chunk.get("document_id"))
                if chunk.get("document_id") is not None
                else None
            ),
            "source_file": chunk.get("source_file"),
            "content": content
        })

    return evidence, valid_chunk_ids


def _validate_judge_payload(
    payload: dict[str, Any],
    valid_chunk_ids: set[str]
) -> dict[str, Any]:

    if not isinstance(payload, dict):
        raise ValueError("Judge response must be a JSON object.")

    assessments = payload.get("claim_assessments")
    clear_abstention = payload.get("is_clear_abstention")
    overall_reason = payload.get("reason")

    if not isinstance(assessments, list):
        raise ValueError("claim_assessments must be a list.")

    if not isinstance(clear_abstention, bool):
        raise ValueError("is_clear_abstention must be boolean.")

    if not isinstance(overall_reason, str):
        raise ValueError("Judge reason must be a string.")

    normalized_assessments = []
    supported_claims = []
    unsupported_claims = []
    unverifiable_claims = []

    for index, item in enumerate(assessments, start=1):

        if not isinstance(item, dict):
            raise ValueError(
                f"Claim assessment {index} must be an object."
            )

        claim = item.get("claim")
        classification = item.get("classification")
        chunk_ids = item.get("supporting_chunk_ids")
        reason = item.get("reason")

        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(
                f"Claim assessment {index} has an invalid claim."
            )

        if classification not in {
            "supported",
            "contradicted",
            "unverifiable"
        }:
            raise ValueError(
                f"Claim assessment {index} has an invalid classification."
            )

        if not isinstance(chunk_ids, list) or not all(
            isinstance(chunk_id, str) for chunk_id in chunk_ids
        ):
            raise ValueError(
                f"Claim assessment {index} has invalid supporting_chunk_ids."
            )

        if not isinstance(reason, str):
            raise ValueError(
                f"Claim assessment {index} has an invalid reason."
            )

        chunk_ids = [chunk_id.strip() for chunk_id in chunk_ids]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                f"Claim assessment {index} contains duplicate chunk IDs."
            )

        unknown_ids = set(chunk_ids) - valid_chunk_ids

        if unknown_ids:
            raise ValueError(
                "Judge returned chunk IDs that were not retrieved: "
                f"{sorted(unknown_ids)}"
            )

        if classification == "supported" and not chunk_ids:
            classification = "unverifiable"
            reason = (
                reason + " " if reason else ""
            ) + (
                "Reclassified as unverifiable because no supporting "
                "retrieved chunk was identified."
            )

        if classification == "unverifiable":
            chunk_ids = []

        if classification == "supported":
            supported_claims.append(claim.strip())

        elif classification == "contradicted":
            unsupported_claims.append(claim.strip())

        else:
            unverifiable_claims.append(claim.strip())

        normalized_assessments.append({
            "claim": claim.strip(),
            "supported": classification == "supported",
            "classification": classification,
            "supporting_chunk_ids": chunk_ids,
            "reason": reason.strip()
        })

    if assessments and clear_abstention:
        raise ValueError(
            "Judge response is inconsistent: claims exist but "
            "is_clear_abstention is true."
        )

    total_claims = (
        len(supported_claims)
        + len(unsupported_claims)
        + len(unverifiable_claims)
    )

    if total_claims:
        faithfulness_score = (
            len(supported_claims) / total_claims
        )
    elif clear_abstention:
        faithfulness_score = 1.0
    else:
        faithfulness_score = None

    return {
        "faithfulness_score": faithfulness_score,
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "unverifiable_claims": unverifiable_claims,
        "claim_assessments": normalized_assessments,
        "faithfulness_reason": overall_reason.strip()
    }


def evaluate_faithfulness(
    question: str,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
    model: str | None = None
) -> dict[str, Any]:
    """
    Judge factual answer claims against retrieved evidence using Groq.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string.")

    evidence, valid_chunk_ids = _prepare_evidence(
        retrieved_chunks
    )

    load_dotenv(
        PROJECT_ROOT / ".env",
        override=False
    )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is required for faithfulness judging."
        )

    judge_model = (
        model
        or os.getenv("GROQ_EVAL_MODEL")
        or os.getenv("GROQ_MODEL")
        or DEFAULT_JUDGE_MODEL
    )

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=judge_model,
        messages=[
            {
                "role": "system",
                "content": JUDGE_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question.strip(),
                        "answer": answer.strip(),
                        "retrieved_evidence": evidence
                    },
                    ensure_ascii=False
                )
            }
        ],
        temperature=0,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "rag_faithfulness_evaluation",
                "strict": True,
                "schema": JUDGE_RESPONSE_SCHEMA
            }
        }
    )

    if not response.choices:
        raise RuntimeError(
            "Groq returned no faithfulness-judge completion."
        )

    content = response.choices[0].message.content

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(
            "Groq returned an empty faithfulness-judge response."
        )

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Faithfulness judge returned invalid JSON."
        ) from error

    result = _validate_judge_payload(
        payload,
        valid_chunk_ids
    )

    result["judge_model"] = judge_model

    return result
