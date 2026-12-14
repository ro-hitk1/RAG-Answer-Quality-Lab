# RAG Answer Quality Lab — Failure Analysis

## 1. Project Overview

The RAG Answer Quality Lab is a retrieval-augmented question-answering system developed over a corpus of 20 HR policy documents. The project includes an evaluation dataset of 50 questions covering answerable, partially answerable, ambiguous, and unanswerable scenarios.

The system uses Gemini embeddings for text representation, ChromaDB for vector storage and similarity-based retrieval, and Groq for answer generation and LLM-based faithfulness evaluation.

The primary objective is to evaluate not only whether the system retrieves relevant documents but also whether its generated answers remain grounded in the retrieved evidence.

## 2. Baseline Evaluation Results

The original evaluation was conducted using 50 questions and a retrieval cutoff of K = 5.

| Metric | Mean score | Questions scored |
|---|---:|---:|
| Document Hit Rate@5 | 1.000 | 48 |
| Document Recall@5 | 0.942 | 48 |
| Chunk Hit Rate@5 | 0.875 | 48 |
| Chunk Recall@5 | 0.760 | 48 |
| Mean Faithfulness | 0.883 | 50 |

All 50 questions completed successfully, with no execution failures. Retrieval metrics were calculated over 48 questions because two questions did not have expected document or chunk IDs. Faithfulness was evaluated across all 50 questions.

These results indicate strong document-level retrieval, but lower chunk-level coverage and some weaknesses in answer faithfulness.

## 3. What Failed and Why

### A. Retrieving the correct document did not always retrieve the correct passage

Document Hit Rate@5 was 1.000, whereas Chunk Hit Rate@5 was 0.875 and Chunk Recall@5 was 0.760.

Six scored questions (Q003, Q023, Q028, Q037, Q039, and Q046) had a chunk hit of zero. This indicates that the retrieval system sometimes identified a relevant document but failed to return the expected passage within the top five chunks.

Possible contributing factors include chunk boundaries, query wording, semantic similarity, and the distribution of relevant information across documents. Document-level retrieval success therefore did not guarantee that the generation model received the precise evidence required to answer the question.

### B. Some generated answers contained insufficiently supported claims

Several questions received faithfulness scores below 1.0. Examples include Q020, Q021, Q022, Q023, and Q028. Q028 received a score of zero, while Q021 received 0.500.

Some of these questions also experienced chunk-level retrieval problems. This suggests that insufficient retrieved evidence may have contributed to weaker answers. However, retrieval metrics alone cannot prove the cause of every faithfulness failure. Answer-generation behavior and judge interpretation may also have contributed.

Ambiguous questions Q036–Q040 also received scores below 1.0. These cases demonstrate that answers to ambiguous questions require careful interpretation and should avoid presenting assumptions as established facts.

### C. Handling unanswerable questions and missing employee information

Questions involving individual employee information exposed an important limitation in the system's abstention behavior.

For example, general PTO policy documents may describe accrual rates, caps, and usage procedures, but they do not necessarily establish an individual employee's current accrued or remaining PTO balance.

Similarly, the benefits material used for Q045 did not identify a confirmed health insurer or employee premium amount.

The original faithfulness scores for Q041, Q045, and Q050 were 0.333, 0.000, and 0.500, respectively.

These results exposed weaknesses in how the answer generator handled missing information. The system needed clearer instructions to distinguish general policy information from individual employee records, avoid estimating unavailable values, and recommend an appropriate next step.

### D. Limitations of automated faithfulness evaluation

The LLM-based judge also introduced evaluation challenges.

The original judge did not consistently distinguish between supported claims, contradicted claims, and information that could not be verified using the retrieved evidence.

A further difficulty involved claims about missing information. The absence of a particular fact from the retrieved chunks does not automatically establish that the entire document corpus lacks that information.

The judge also had difficulty distinguishing factual assertions from operational recommendations. For example, recommending that an employee consult HR is not necessarily a factual claim about an existing company procedure.

These limitations show that automated faithfulness scores should be interpreted as estimates rather than definitive measurements of correctness or completeness.

## 4. Improvements Implemented and Regression Testing

The answer-generation instructions were revised to strengthen evidence-grounding, source separation, template handling, and abstention behavior. Additional instructions were introduced to prevent the system from inventing individual employee information and to recommend appropriate next steps when the retrieved evidence was insufficient.

The faithfulness judge was also updated to classify claims into three categories:

- **Supported:** Directly supported by retrieved evidence.
- **Contradicted:** Directly contradicted by retrieved evidence.
- **Unverifiable:** Neither established nor contradicted by retrieved evidence.

Targeted regression tests were conducted on Q041, Q045, and Q050. Existing retrieved chunks were reused, while answers were regenerated using the revised instructions.

| Question | Original faithfulness | Updated faithfulness |
|---|---:|---:|
| Q041 | 0.333 | 1.000 |
| Q045 | 0.000 | 1.000 |
| Q050 | 0.500 | 0.667 |

Q041 improved because the revised answer clearly distinguished general PTO rules from individual employee balances and recommended consulting an authorized HR record or contacting HR.

Q045 improved because the revised answer avoided inventing an insurer or premium amount. However, the answer still omitted useful context about the benefits document's template placeholder and its referral to HR. This demonstrates that high faithfulness does not automatically guarantee answer completeness.

Q050 improved partially. The judge classified the recommendation to consult an authorized HR system as unverifiable because the retrieved evidence did not explicitly establish that procedure. This exposed a remaining inconsistency in how the judge evaluates operational guidance.

These three results represent targeted regression experiments. They should not be interpreted as a new, consistently evaluated 50-question benchmark because the remaining 47 questions retain results from the earlier evaluation configuration.

## 5. Remaining Limitations and Future Improvements

The project highlights several areas for further development:

1. **Improve chunk-level retrieval:** Experiment with chunk size, overlap, and retrieval strategies to improve passage-level coverage without sacrificing document-level performance.
2. **Improve answer completeness:** Ensure that answers include relevant qualifications, template context, and available next steps while remaining strictly grounded in retrieved evidence.
3. **Strengthen abstention behavior:** Test more unanswerable questions and ensure the system does not estimate or fabricate missing employee-specific information.
4. **Improve judge reliability:** Compare automated assessments against manually reviewed examples and evaluate consistency when handling missing information and operational recommendations.
5. **Run a consistent final benchmark:** Evaluate all 50 questions using one consistent answer-generation and judge configuration before publishing any updated aggregate faithfulness score.

## 6. Conclusion

The evaluation demonstrates that strong document-level retrieval does not necessarily guarantee precise passage retrieval or fully faithful answers. The main observed challenges involved missed relevant chunks, insufficiently supported claims, incomplete answers, unanswerable questions, and limitations in automated LLM-based judging.

The targeted improvements produced substantial faithfulness gains for Q041 and Q045, while Q050 demonstrated that some judge limitations remain unresolved.

An important finding from this project is that RAG quality cannot be measured through retrieval success or answer faithfulness alone. A reliable evaluation process must also consider answer completeness, evidence attribution, abstention behavior, and the limitations of automated judging.

The project therefore provides both a working RAG evaluation pipeline and a documented analysis of its practical failure modes, improvements, and remaining limitations.