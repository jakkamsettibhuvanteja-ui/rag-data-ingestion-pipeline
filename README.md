# RAG Data Ingestion Pipeline

A modular Retrieval-Augmented Generation (RAG) data ingestion and retrieval pipeline built with Python, Gemini Embeddings, FAISS, BM25, and LangChain.

The project focuses on preparing unstructured documents for retrieval by implementing document loading, text preprocessing, multiple chunking strategies, embedding generation, vector indexing, keyword retrieval, hybrid retrieval, and experimental evaluation.

## Project Overview

Retrieval-Augmented Generation (RAG) improves language model responses by retrieving relevant external information before generating an answer.

This project implements the ingestion and retrieval foundation of a RAG system. It supports multiple document formats and compares different chunking and retrieval techniques through a reproducible evaluation workflow.

## Features

- Document loading from TXT, PDF, and DOCX files.
- Text preprocessing and normalization.
- Fixed-size, sentence-based, paragraph-based, recursive, and semantic chunking.
- Gemini embedding generation.
- FAISS vector indexing and similarity search.
- BM25 keyword-based retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Parent-Child retrieval.
- Index persistence and loading.
- Retrieval evaluation using Precision@K, Recall@K, and Mean Reciprocal Rank.
- Chunking and retrieval experiments.
- Automated Markdown evaluation report generation.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Google Gemini Embeddings | Text vector generation |
| LangChain | Text splitting and embedding integration |
| FAISS | Vector indexing and similarity search |
| BM25 | Keyword-based retrieval |
| NumPy | Numerical operations |
| PyPDF | PDF document loading |
| python-docx | DOCX document loading |
| pytest | Automated testing |

## Project Structure

```text
rag_data_ingestion_pipeline/
│
├── data/
│   ├── raw/
│   │   ├── sample.txt
│   │   ├── machine_learning.txt
│   │   ├── python_programming.txt
│   │   └── evaluation_queries.json
│   │
│   └── processed/
│
├── src/
│   └── rag_ingestion/
│       ├── __init__.py
│       ├── models.py
│       ├── loaders.py
│       ├── preprocessing.py
│       ├── chunking.py
│       ├── pipeline.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── bm25_store.py
│       ├── hybrid_retriever.py
│       ├── parent_child_retriever.py
│       ├── semantic_chunking.py
│       └── evaluation.py
│
├── tests/
│
├── reports/
│   ├── chunking_experiment.py
│   ├── chunking_experiment.json
│   ├── retrieval_experiment.py
│   ├── retrieval_experiment.json
│   ├── generate_report.py
│   └── evaluation_report.md
│
├── .env.example
├── .gitignore
├── requirements.txt
├── run_pipeline.py
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd rag_data_ingestion_pipeline
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```text
GOOGLE_API_KEY=your_google_api_key_here
```

Obtain your API key through Google AI Studio.

**Security:** Never commit your actual `.env` file or API key to GitHub.

## Running the Pipeline

Place supported documents inside:

```text
data/raw/
```

Run the ingestion pipeline:

```powershell
python run_pipeline.py
```

The pipeline loads documents, preprocesses their content, generates chunks, builds retrieval indexes, and saves the resulting stores under `data/processed/`.

## Chunking Strategies

The project implements five chunking approaches:

1. **Fixed-size chunking:** Splits documents into character-based chunks with configurable overlap.
2. **Sentence-based chunking:** Groups sentences while respecting the configured chunk size.
3. **Paragraph-based chunking:** Preserves paragraph boundaries where possible.
4. **Recursive chunking:** Uses hierarchical separators to split text while attempting to preserve natural text structure.
5. **Semantic chunking:** Uses embedding similarity between adjacent sentences to identify potential topic boundaries.

## Retrieval Approaches

### FAISS Vector Retrieval

Converts document chunks into embeddings and retrieves semantically similar content using vector similarity.

### BM25 Retrieval

Uses keyword-based ranking to retrieve documents based on query terms and their importance in the indexed corpus.

### Hybrid Retrieval

Combines vector and keyword retrieval rankings using Reciprocal Rank Fusion.

### Parent-Child Retrieval

Searches smaller child chunks and returns their corresponding larger parent chunks to provide broader context.

## Evaluation

The project evaluates retrieval performance using:

- **Precision@K:** Proportion of retrieved result positions that are relevant.
- **Recall@K:** Proportion of expected relevant sources retrieved.
- **Mean Reciprocal Rank (MRR):** Measures the ranking position of the first relevant result.
- **Indexing Time:** Measures the time required to build the vector index during chunking experiments.
- **Evaluation Time:** Measures the execution time of retrieval evaluation queries.

Run the experiments:

```powershell
python reports/chunking_experiment.py
python reports/retrieval_experiment.py
```

Generate the final evaluation report:

```powershell
python reports/generate_report.py
```

The generated report is available at:

```text
reports/evaluation_report.md
```

## Testing

Run the test suite:

```powershell
python -m pytest -v
```

Check Python syntax:

```powershell
python -m compileall -q src tests reports
```

## Limitations and Future Improvements

- Expand the evaluation dataset with more documents and queries.
- Introduce manually labelled chunk-level relevance judgments.
- Improve document loading to support tables, headers, and other structured content.
- Explore more advanced semantic chunking techniques.
- Add robust retry and rate-limit handling for embedding API requests.
- Improve retrieval evaluation with additional ranking metrics.
- Integrate a language model to build a complete RAG question-answering application.

## Project Scope

This implementation concentrates on the data ingestion, chunking, indexing, retrieval, and evaluation components of a RAG architecture. It does not currently implement a complete answer-generation pipeline.

## License

This project is available for educational and experimental purposes.
