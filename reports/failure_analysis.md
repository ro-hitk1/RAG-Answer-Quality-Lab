# RAG Answer Quality Lab — Failure Analysis

## 1. Project Overview

The RAG Answer Quality Lab is a retrieval-augmented question-answering system built using a collection of 20 HR policy documents. To evaluate its performance, I created a dataset of 50 questions covering different scenarios, including questions that are answerable, partially answerable, ambiguous, or unanswerable using the available documents.

The system uses Gemini embeddings to represent document content, ChromaDB to store and retrieve relevant information, and Groq for answer generation and LLM-based faithfulness evaluation.

The main goal of this project was to look beyond whether the system could generate an answer. I also wanted to understand whether it could retrieve the right information and whether its answers were actually supported by the retrieved evidence.

## 2. Baseline Evaluation Results

I initially evaluated the system using all 50 questions with a retrieval cutoff of K = 5.

| Metric | Mean score | Questions scored |
|---|---:|---:|
| Document Hit Rate@5 | 1.000 | 48 |
| Document Recall@5 | 0.942 | 48 |
| Chunk Hit Rate@5 | 0.875 | 48 |
| Chunk Recall@5 | 0.760 | 48 |
| Mean Faithfulness | 0.883 | 50 |

All 50 questions completed successfully, with no execution failures. The retrieval metrics were calculated over 48 questions because two questions did not have expected document or chunk IDs. Faithfulness was evaluated across all 50 questions.

At first glance, the results look strong at the document level. However, the chunk-level scores are lower, which points to an important issue: finding the correct document does not always mean finding the exact passage needed to answer the question.

The faithfulness score also indicates that some generated answers were not fully supported by the retrieved information.

## 3. What Failed and Why

### A. Finding the right document did not always mean finding the right passage

One of the clearest findings from the evaluation was the difference between document-level and chunk-level retrieval performance.

Document Hit Rate@5 reached 1.000, while Chunk Hit Rate@5 was 0.875 and Chunk Recall@5 was 0.760.

Six scored questions — Q003, Q023, Q028, Q037, Q039, and Q046 — had a chunk hit of zero. In these cases, the system did not retrieve any of the expected chunks within the top five results.

This suggests that the retriever could identify a relevant document but still miss the specific passage containing the information needed to answer the question.

There are several possible reasons for this. Relevant information may have been split across chunk boundaries, the wording of a question may not have matched the wording in the document closely enough, or semantically similar passages may have ranked higher than the expected passage.

Whatever the cause, the result highlights an important limitation: retrieving a relevant document is not enough if the generation model does not receive the right supporting text.

### B. Some generated answers included claims that were not fully supported

The evaluation also identified questions where the generated answers did not receive a perfect faithfulness score.

Examples include Q020, Q021, Q022, Q023, and Q028. Q028 received a score of 0.000, while Q021 received 0.500.

Some of these questions also had chunk-level retrieval problems. This suggests that missing or incomplete evidence may have affected the generated answers. However, retrieval results alone cannot explain every faithfulness failure. The way the answer generator interpreted the available context, as well as how the evaluation judge assessed the answer, may also have played a role.

Questions Q036–Q040 presented another challenge because they were ambiguous. These cases showed that the system needs to be careful when interpreting questions that can have more than one meaning. It should avoid turning assumptions into statements that sound like confirmed facts.

### C. Handling unanswerable questions and missing employee information

Questions involving individual employee information exposed another weakness in the original system: knowing when not to answer.

For example, an HR policy may explain PTO accrual rates, limits, and usage procedures. However, this information does not tell the system how much PTO a particular employee has currently accrued or how much they have left.

The benefits-related question Q045 raised a similar issue. The available benefits material did not identify a confirmed health insurer or provide an employee premium amount.

The original faithfulness scores for Q041, Q045, and Q050 were 0.333, 0.000, and 0.500, respectively.

These results showed that the answer generator needed clearer instructions for handling missing information. It had to distinguish between general policy rules and individual employee records, avoid making up values that were not available, and provide a sensible next step when the documents could not answer a question.

### D. The automated faithfulness judge had its own limitations

The answer generator was not the only part of the system that needed improvement. The LLM-based evaluation judge also produced some challenges.

In the original version, the judge did not always distinguish clearly between information that was supported by the retrieved evidence, information that was contradicted by it, and information that simply could not be verified.

One important distinction is that failing to find a fact in the retrieved chunks does not prove that the fact is missing from the entire document collection. The judge needs to be careful not to treat these two situations as the same.

It also struggled with operational recommendations. For example, suggesting that an employee contact HR is different from making a factual claim that a particular company procedure exists. A recommendation should not automatically be judged in the same way as a factual statement.

This made one thing clear: automated faithfulness scores are useful for evaluation, but they should not be treated as perfect measurements of answer correctness or completeness.

## 4. Improvements Implemented and Regression Testing

After reviewing the initial results, I made changes to both the answer-generation instructions and the faithfulness judge.

The answer-generation instructions were revised to place more emphasis on using retrieved evidence, keeping different policy sources separate, handling template content carefully, and abstaining when the available information was insufficient.

I also added clearer instructions to prevent the system from inventing individual employee information and to encourage it to suggest an appropriate next step when it could not provide a reliable answer.

The faithfulness judge was updated to classify each claim into one of three categories:

- **Supported:** The retrieved evidence directly supports the claim.
- **Contradicted:** The retrieved evidence directly conflicts with the claim.
- **Unverifiable:** The retrieved evidence neither establishes nor contradicts the claim.

To check whether these changes helped, I ran targeted regression tests on Q041, Q045, and Q050. I reused the existing retrieved chunks and regenerated the answers using the revised instructions.

| Question | Original faithfulness | Updated faithfulness |
|---|---:|---:|
| Q041 | 0.333 | 1.000 |
| Q045 | 0.000 | 1.000 |
| Q050 | 0.500 | 0.667 |

**Q041:** The revised answer clearly separated general PTO rules from an individual employee's actual balance. Instead of guessing the missing information, it recommended checking an authorized HR record or contacting HR. This resulted in a faithfulness score of 1.000.

**Q045:** The revised answer avoided making up an insurer or premium amount, which improved its faithfulness score to 1.000. However, it still missed some useful context: the benefits document contained a template placeholder and referred employees to HR for further details. This was a useful reminder that an answer can be faithful to the evidence without being complete.

**Q050:** The score improved from 0.500 to 0.667. However, the judge still classified the recommendation to consult an authorized HR system as unverifiable because the retrieved evidence did not explicitly confirm that procedure. This showed that the revised judge still had difficulty evaluating certain types of operational guidance.

These results are from three targeted regression tests, not a new full evaluation. The other 47 questions still have results from the original configuration, so the updated scores should not be presented as a new 50-question benchmark.

## 5. Remaining Limitations and Future Improvements

Although the changes improved the handling of some questions, there are still areas where the system could perform better.

1. **Improve chunk-level retrieval:** Experiment with different chunk sizes, overlap settings, and retrieval strategies to improve the chances of finding the exact passages needed to answer questions.

2. **Improve answer completeness:** Make sure answers include relevant qualifications, template context, and available next steps without introducing information that is not supported by the retrieved evidence.

3. **Strengthen abstention behavior:** Test more unanswerable questions and check whether the system consistently avoids estimating or inventing missing employee-specific information.

4. **Improve judge reliability:** Compare the automated judge's assessments against manually reviewed examples. This would help identify where the judge struggles with missing information, unsupported claims, and operational recommendations.

5. **Run a consistent final benchmark:** After making further improvements, evaluate all 50 questions using the same answer-generation and judge configuration. This would provide a fair basis for comparing the updated results with the original baseline.

## 6. Conclusion

The evaluation showed that achieving strong document-level retrieval does not automatically lead to accurate passage retrieval or fully faithful answers.

The main issues I observed were missed relevant chunks, claims that were not sufficiently supported, incomplete answers, difficulties with unanswerable questions, and limitations in the automated LLM-based judge.

The targeted improvements made a noticeable difference for Q041 and Q045. Q050 also improved, although it revealed that some inconsistencies in how the judge handles operational recommendations still need attention.

One of the most important lessons from this project is that RAG performance cannot be judged by retrieval scores or faithfulness scores alone. It is also important to consider whether an answer is complete, whether its claims can be traced back to evidence, whether the system knows when to abstain, and whether the evaluation process itself is reliable.

Overall, this project gave me an opportunity to build a working RAG evaluation pipeline and, just as importantly, examine where it falls short. The failure cases and regression tests helped identify practical improvements while also showing which problems remain unresolved.