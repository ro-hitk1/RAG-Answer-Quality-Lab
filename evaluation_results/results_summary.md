# RAG Evaluation Results

- Questions evaluated: 3
- Successful questions: 3
- Failed questions: 0
- Retrieval cutoff (K): 5

## Aggregate Metrics

Metric values are macro-averages across questions with a defined score. Values range from 0 to 1. N/A means no question was scored for that metric.

| Metric | Mean score | Questions scored |
|---|---:|---:|
| Document Hit Rate@K | 1.000 | 3 |
| Document Recall@K | 1.000 | 3 |
| Chunk Hit Rate@K | 0.667 | 3 |
| Chunk Recall@K | 0.667 | 3 |
| Mean Faithfulness | 0.889 | 3 |

## Per-question Results

| Question ID | Answerability | Status | Document Hit | Chunk Hit | Faithfulness |
|---|---|---|---:|---:|---:|
| Q001 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q002 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q003 | partially_answerable | success | 1.000 | 0.000 | 0.667 |

## Metric Definitions

- **Hit@K:** 1 when at least one expected ID appears in the top-K results; otherwise 0.
- **Recall@K:** Fraction of expected IDs found in the top-K results.
- **Faithfulness:** Proportion of factual answer claims judged supported by retrieved evidence.
- Questions with no expected IDs are excluded from the corresponding retrieval metric.
- Faithfulness is an automated LLM-judge estimate. It does not measure answer completeness or legal correctness.
