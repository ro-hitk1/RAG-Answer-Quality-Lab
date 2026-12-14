# RAG Evaluation Results

- Questions evaluated: 50
- Successful questions: 50
- Failed questions: 0
- Retrieval cutoff (K): 5

## Aggregate Metrics

Metric values are macro-averages across questions with a defined score. Values range from 0 to 1. N/A means no question was scored for that metric.

| Metric | Mean score | Questions scored |
|---|---:|---:|
| Document Hit Rate@K | 1.000 | 48 |
| Document Recall@K | 0.942 | 48 |
| Chunk Hit Rate@K | 0.875 | 48 |
| Chunk Recall@K | 0.760 | 48 |
| Mean Faithfulness | 0.883 | 50 |

## Per-question Results

| Question ID | Answerability | Status | Document Hit | Chunk Hit | Faithfulness |
|---|---|---|---:|---:|---:|
| Q001 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q002 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q003 | partially_answerable | success | 1.000 | 0.000 | 0.667 |
| Q004 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q005 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q006 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q007 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q008 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q009 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q010 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q011 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q012 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q013 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q014 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q015 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q016 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q017 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q018 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q019 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q020 | answerable | success | 1.000 | 1.000 | 0.667 |
| Q021 | answerable | success | 1.000 | 1.000 | 0.500 |
| Q022 | partially_answerable | success | 1.000 | 1.000 | 0.750 |
| Q023 | answerable | success | 1.000 | 0.000 | 0.500 |
| Q024 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q025 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q026 | unanswerable | success | 1.000 | 1.000 | 1.000 |
| Q027 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q028 | partially_answerable | success | 1.000 | 0.000 | 0.000 |
| Q029 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q030 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q031 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q032 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q033 | partially_answerable | success | 1.000 | 1.000 | 1.000 |
| Q034 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q035 | answerable | success | 1.000 | 1.000 | 1.000 |
| Q036 | ambiguous | success | 1.000 | 1.000 | 0.833 |
| Q037 | ambiguous | success | 1.000 | 0.000 | 0.857 |
| Q038 | ambiguous | success | 1.000 | 1.000 | 0.800 |
| Q039 | ambiguous | success | 1.000 | 0.000 | 0.857 |
| Q040 | ambiguous | success | 1.000 | 1.000 | 0.889 |
| Q041 | unanswerable | success | N/A | N/A | 0.333 |
| Q042 | unanswerable | success | 1.000 | 1.000 | 1.000 |
| Q043 | unanswerable | success | 1.000 | 1.000 | 1.000 |
| Q044 | unanswerable | success | 1.000 | 1.000 | 1.000 |
| Q045 | unanswerable | success | 1.000 | 1.000 | 0.000 |
| Q046 | unanswerable | success | 1.000 | 0.000 | 1.000 |
| Q047 | unanswerable | success | 1.000 | 1.000 | 1.000 |
| Q048 | unanswerable | success | 1.000 | 1.000 | 1.000 |
| Q049 | unanswerable | success | 1.000 | 1.000 | 1.000 |
| Q050 | unanswerable | success | N/A | N/A | 0.500 |

## Metric Definitions

- **Hit@K:** 1 when at least one expected ID appears in the top-K results; otherwise 0.
- **Recall@K:** Fraction of expected IDs found in the top-K results.
- **Faithfulness:** Proportion of factual answer claims judged supported by retrieved evidence.
- Questions with no expected IDs are excluded from the corresponding retrieval metric.
- Faithfulness is an automated LLM-judge estimate. It does not measure answer completeness or legal correctness.
