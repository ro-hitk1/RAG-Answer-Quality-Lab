# RAG Answer Quality Lab

An evaluation-focused Retrieval-Augmented Generation (RAG) system for answering questions over HR policy documents and measuring retrieval quality and answer faithfulness.

The project combines semantic search, evidence-grounded answer generation, and an LLM-based evaluation harness to assess how reliably a RAG system retrieves relevant information and generates answers supported by its retrieved context.

## Project Overview

The RAG Answer Quality Lab contains a corpus of 20 HR policy documents and an evaluation dataset of 50 questions.

The system evaluates two important dimensions of RAG quality:

- **Retrieval quality:** Whether the system retrieves the expected documents and relevant text chunks.
- **Answer faithfulness:** Whether factual claims in generated answers are supported by the retrieved evidence.

The project also includes a Streamlit interface for asking questions, exploring evaluation results, running evaluations, and inspecting documented failure cases.

## Architecture

The project follows a four-stage RAG pipeline.

### 1. Document Ingestion

- Loads PDF and DOCX policy documents.
- Extracts and normalizes document text.
- Preserves document metadata and source information.
- Saves processed documents in JSONL format.

### 2. Chunking and Embedding

- Splits documents into smaller text chunks.
- Uses a chunk size of 800 characters and an overlap of 150 characters.
- Generates embeddings using Google's Gemini embedding model.
- Stores vectors and metadata in ChromaDB.

### 3. Retrieval and Answer Generation

- Converts user questions into query embeddings.
- Searches the ChromaDB collection using cosine similarity.
- Retrieves the top-K relevant chunks.
- Passes retrieved evidence to a Groq-hosted language model.
- Generates answers grounded in the retrieved policy context.

### 4. Evaluation

The evaluation harness uses a dataset of 50 questions with expected document and chunk references, where available.

It evaluates retrieval performance using document-level and chunk-level metrics and measures answer faithfulness using a Groq-based LLM judge.

Evaluation results are generated in JSON, CSV, and Markdown formats.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Embedding model | Gemini Embedding (`gemini-embedding-001`) |
| Vector database | ChromaDB |
| Answer generation | Groq API |
| Faithfulness evaluation | Groq-based LLM judge |
| Document processing | PyPDF, python-docx |
| Data processing | Pandas |
| Frontend | Streamlit |
| Evaluation reports | JSON, CSV, Markdown |

## Repository Structure

```text
RAG-Answer-Quality-Lab/
│
├── config/
│
├── data/
│   ├── raw/
│   │   └── hr_policies/
│   ├── processed/
│   │   ├── documents.jsonl
│   │   └── chunks.jsonl
│   ├── chromadb/
│   └── evaluation/
│       ├── evaluation_questions.json
│       └── ground_truth.json
│
├── src/
│   ├── ingestion/
│   │   ├── document_loader.py
│   │   └── text_chunker.py
│   │
│   ├── embeddings/
│   │   └── gemini_embedder.py
│   │
│   ├── retrieval/
│   │   └── retriever.py
│   │
│   ├── generation/
│   │   └── answer_generator.py
│   │
│   └── evaluation/
│       ├── evaluation_runner.py
│       ├── retrieval_evaluator.py
│       ├── faithfulness_evaluator.py
│       ├── judge.py
│       └── report_generator.py
│
├── frontend/
│   ├── app.py
│   └── pages/
│       ├── 1_Ask_HR_Policies.py
│       ├── 2_Evaluation_Dashboard.py
│       ├── 3_Evaluation_Runner.py
│       ├── 4_Question_Level_Results.py
│       └── 5_Failure_Analysis.py
│
├── evaluation_results/
│   ├── full_run_50q/
│   └── full_run_50q_baseline/
│
├── reports/
│   └── failure_analysis.md
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Prerequisites

Before running the project, install:

- Python
- pip
- A Google Gemini API key
- A Groq API key

The project uses separate API credentials for embedding generation and LLM-based answer generation and evaluation.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ro-hitk1/RAG-Answer-Quality-Lab.git
cd RAG-Answer-Quality-Lab
```

Replace the placeholder with your actual public repository URL after publishing it.

### 2. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

Add your own API credentials:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Optional model configuration variables, when supported by the current code:

```env
GROQ_MODEL=your_groq_generation_model
GROQ_EVAL_MODEL=your_groq_judge_model
```

Never commit `.env` or expose API credentials in source code, screenshots, or public documentation.

## Running the RAG Pipeline

Run the following steps from the project root.

### Step 1: Extract and process documents

```powershell
python -m src.ingestion.document_loader
```

The processed document records are saved to:

```text
data/processed/documents.jsonl
```

### Step 2: Split documents into chunks

```powershell
python -m src.ingestion.text_chunker
```

The generated chunks are saved to:

```text
data/processed/chunks.jsonl
```

The current chunking configuration uses:

- Chunk size: 800 characters
- Chunk overlap: 150 characters

### Step 3: Generate embeddings and index the chunks

```powershell
python -m src.embeddings.gemini_embedder
```

This step generates Gemini embeddings and stores them in the persistent ChromaDB collection.

Configuration:

- Embedding model: `gemini-embedding-001`
- Embedding dimension: 3072
- Collection name: `hr_policy_chunks`
- Similarity space: Cosine

The vector database is stored in:

```text
data/chromadb/
```

**Note:** Embedding generation makes Gemini API calls. Run the ingestion and indexing pipeline when setting up or rebuilding the document corpus, rather than every time you launch the frontend.

## Running the Application

Start the Streamlit application:

```powershell
python -m streamlit run frontend/app.py
```

The application provides five pages:

| Page | Functionality |
|---|---|
| Ask HR Policies | Submit questions and inspect evidence-grounded answers |
| Evaluation Dashboard | Explore aggregate retrieval and faithfulness metrics |
| Evaluation Runner | Execute full or selective evaluations |
| Question-Level Results | Inspect individual questions and claim assessments |
| Failure Analysis | Review failure cases, improvements, and limitations |

The dashboard and results pages read saved reports and do not require model API calls to display existing evaluation data.

Submitting a question through the Q&A page invokes the retrieval and answer-generation pipeline.

## Running the Evaluation Harness

The evaluation dataset and ground-truth references are stored in:

```text
data/evaluation/
├── evaluation_questions.json
└── ground_truth.json
```

### Run the complete evaluation

```powershell
python -m src.evaluation.evaluation_runner --top-k 5
```

The evaluation runner processes the question dataset, evaluates retrieval and answer faithfulness, and generates reports.

### Run a selected question range

Example: evaluate questions 41–50.

```powershell
python -u -m src.evaluation.evaluation_runner --top-k 5 --start-index 41 --end-index 50 --output-dir evaluation_results/full_run_50q
```

### Regenerate selected successful questions

To regenerate answers and re-evaluate selected questions while reusing available retrieved chunks:

```powershell
python -u -m src.evaluation.evaluation_runner --top-k 5 --start-index 41 --end-index 50 --output-dir evaluation_results/full_run_50q --regenerate-selected
```

Existing successful results are preserved by the runner unless regeneration is explicitly requested.

**API usage:** Answer generation and faithfulness judging make Groq API calls. Query embedding generation makes Gemini API calls when retrieval is performed. Selective execution can reduce unnecessary API consumption during debugging and regression testing.

### Evaluation output files

The evaluation runner generates:

```text
evaluation_results/full_run_50q/
│
├── results.json
├── results.csv
├── results_summary.md
└── results_checkpoint.json
```

- `results.json`: Complete question-level evaluation records and aggregate metrics.
- `results.csv`: Tabular evaluation results.
- `results_summary.md`: Human-readable evaluation summary.
- `results_checkpoint.json`: Checkpoint data used by the runner.

## Evaluation Metrics

The evaluation harness measures five metrics.

### 1. Document Hit Rate@K

Measures whether at least one expected document appears in the top-K retrieved results.

A score of 1 means at least one expected document was retrieved.

### 2. Document Recall@K

Measures the proportion of expected documents successfully retrieved in the top-K results.

### 3. Chunk Hit Rate@K

Measures whether at least one expected chunk appears in the top-K retrieved results.

### 4. Chunk Recall@K

Measures the proportion of expected chunks retrieved in the top-K results.

### 5. Mean Faithfulness

Measures the proportion of factual claims judged to be supported by the retrieved evidence.

The LLM-based judge distinguishes between:

- Supported claims
- Contradicted claims
- Unverifiable claims

Unverifiable claims do not receive support credit.

A clear abstention without unsupported factual claims is treated as faithful.

All metrics are evaluated on a scale from 0 to 1.

Retrieval metrics exclude questions without expected document or chunk IDs. Aggregate values are macro-averages across questions with defined scores.

## Original Evaluation Results

The original evaluation included 50 questions with a retrieval cutoff of K = 5.

| Metric | Mean score | Questions scored |
|---|---:|---:|
| Document Hit Rate@5 | 1.000 | 48 |
| Document Recall@5 | 0.942 | 48 |
| Chunk Hit Rate@5 | 0.875 | 48 |
| Chunk Recall@5 | 0.760 | 48 |
| Mean Faithfulness | 0.883 | 50 |

All 50 questions completed successfully, with zero execution failures.

These figures represent the original consistent evaluation baseline.

### Targeted Regression Experiments

After revising answer-generation instructions and the faithfulness judge, three initially weak questions were tested again using their previously retrieved chunks.

| Question ID | Original faithfulness | Updated faithfulness |
|---|---:|---:|
| Q041 | 0.333 | 1.000 |
| Q045 | 0.000 | 1.000 |
| Q050 | 0.500 | 0.667 |

These are targeted regression results, not a uniformly re-evaluated 50-question benchmark. They are reported separately from the original aggregate results.

## Failure Analysis

The project's failure analysis is documented in:

```text
reports/failure_analysis.md
```

The analysis covers:

- Document-level retrieval success versus chunk-level retrieval misses.
- Unsupported or insufficiently grounded answer claims.
- Abstention challenges for unanswerable questions.
- Ambiguous questions and incomplete answers.
- Limitations of automated LLM-based faithfulness judging.
- Targeted improvements and remaining limitations.

The main observation is that retrieving the correct document does not always guarantee retrieval of the exact evidence required to answer the question.

## Known Limitations

1. Document-level retrieval performance is stronger than chunk-level retrieval coverage.
2. Faithfulness scores are automated LLM-judge estimates and may contain evaluation errors.
3. A high faithfulness score does not necessarily indicate answer completeness.
4. Missing information in retrieved chunks does not automatically prove that the entire corpus lacks that information.
5. General HR policy documents cannot establish individual employee records such as personal PTO balances.
6. Targeted regression experiments do not replace a consistently configured full evaluation.

## Future Improvements

- Experiment with chunk sizes, overlap, and retrieval strategies.
- Improve passage-level retrieval coverage.
- Strengthen handling of partially answerable and ambiguous questions.
- Improve abstention behavior for missing employee-specific information.
- Validate LLM-judge results against manually reviewed examples.
- Run a consistent full-dataset benchmark after major prompt or judge changes.


## License

Add an appropriate license before distributing the repository publicly.
