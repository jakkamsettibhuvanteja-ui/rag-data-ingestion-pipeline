# RAG Data Ingestion Pipeline
## Experimental Evaluation Report

### 1. Introduction

This report evaluates different document chunking strategies and retrieval
approaches implemented in the RAG Data Ingestion Pipeline.

The experiments compare retrieval quality and execution performance using
a common evaluation dataset.

### 2. Chunking Strategy Evaluation

The following strategies were evaluated:

- Fixed-size chunking
- Sentence-based chunking
- Paragraph-based chunking
- Recursive character chunking
- Semantic chunking

#### Experimental Results

| Strategy | Chunks | Average Length | Indexing Time (s) | Precision@3 | Recall@3 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 23 | 450.39 | 2.6001 | 0.3333 | 1.0000 | 1.0000 |
| sentence | 26 | 364.69 | 2.5568 | 0.3333 | 1.0000 | 1.0000 |
| paragraph | 22 | 432.05 | 2.2848 | 0.3333 | 1.0000 | 1.0000 |
| recursive | 23 | 417.57 | 2.2458 | 0.3333 | 1.0000 | 1.0000 |

### 3. Retrieval Strategy Evaluation

The following retrieval approaches were compared:

- FAISS vector retrieval
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- Parent-Child retrieval

#### Experimental Results

| Retriever | Precision@3 | Recall@3 | MRR | Evaluation Time (s) |
|---|---:|---:|---:|---:|
| FAISS | 0.3333 | 1.0000 | 1.0000 | 6.9906 |
| BM25 | 0.3333 | 1.0000 | 0.9000 | 0.0018 |
| Hybrid | 0.3333 | 1.0000 | 1.0000 | 5.4067 |
| Parent-Child | 0.3333 | 1.0000 | 1.0000 | 5.4345 |

### 4. Evaluation Metrics

**Precision@K**

Measures the proportion of retrieved results considered relevant
among the top K result positions.

**Recall@K**

Measures the proportion of expected relevant sources retrieved
within the top K results.

**Mean Reciprocal Rank (MRR)**

Measures how highly the first relevant result is ranked.
Higher MRR indicates that relevant results appear earlier.

**Indexing Time**

Measures the time taken to create and populate the vector index
during the chunking experiment. It includes embedding API latency.

**Evaluation Time**

Measures the time taken to execute the evaluation queries for
each retrieval approach.

### 5. Experimental Observations

- The highest chunking MRR was achieved by **fixed** (1.0000).
- The fastest measured chunking/indexing run was **recursive** (2.2458 seconds).
- The highest retrieval MRR was achieved by **FAISS** (1.0000).
- The fastest measured retrieval evaluation was **BM25** (0.0018 seconds).

### 6. Limitations

- The evaluation dataset contains only five queries.
- Only two source documents are used in the current sample dataset.
- Relevance is evaluated at the source-document level rather than
  individual chunk level.
- The current results may not generalize to larger document collections.
- Embedding API latency and rate limits can influence execution time.
- Results can vary depending on the evaluation dataset and retrieval
  configuration.
- The experiment does not evaluate the quality of generated answers
  because it focuses on ingestion and retrieval rather than generation.

### 7. Conclusion

The experiments provide an initial comparison of document chunking
and retrieval techniques for a Retrieval-Augmented Generation pipeline.

Different chunking strategies affect document segmentation, while
retrieval approaches use different mechanisms to identify relevant
information.

The experimental results should be interpreted in the context of
the small evaluation dataset and the source-level relevance metric.
Further testing with a larger dataset and chunk-level relevance labels
would provide a more reliable assessment.

---

**Project:** RAG Data Ingestion Pipeline

**Evaluation:** Chunking and Retrieval Experiments

**Report format:** Markdown
