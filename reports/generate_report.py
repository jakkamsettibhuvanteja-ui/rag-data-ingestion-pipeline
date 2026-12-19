
import json
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports"

CHUNKING_FILE = REPORT_DIR / "chunking_experiment.json"
RETRIEVAL_FILE = REPORT_DIR / "retrieval_experiment.json"

OUTPUT_FILE = REPORT_DIR / "evaluation_report.md"


# --------------------------------------------------
# 2. LOAD EXPERIMENT RESULTS
# --------------------------------------------------

def load_json_file(file_path: Path):
    """Load JSON experiment results."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required experiment file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 3. FORMAT METRICS
# --------------------------------------------------

def format_metric(value):
    """Format a numerical metric to four decimal places."""

    return f"{value:.4f}"


# --------------------------------------------------
# 4. GENERATE CHUNKING COMPARISON TABLE
# --------------------------------------------------

def generate_chunking_table(results):

    lines = [
        "| Strategy | Chunks | Average Length | Indexing Time (s) | Precision@3 | Recall@3 | MRR |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]

    for result in results:

        lines.append(
            f"| {result['strategy']} "
            f"| {result['number_of_chunks']} "
            f"| {result['average_chunk_length']:.2f} "
            f"| {result['indexing_time_seconds']:.4f} "
            f"| {format_metric(result['precision_at_k'])} "
            f"| {format_metric(result['recall_at_k'])} "
            f"| {format_metric(result['mrr'])} |"
        )

    return "\n".join(lines)


# --------------------------------------------------
# 5. GENERATE RETRIEVAL COMPARISON TABLE
# --------------------------------------------------

def generate_retrieval_table(results):

    lines = [
        "| Retriever | Precision@3 | Recall@3 | MRR | Evaluation Time (s) |",
        "|---|---:|---:|---:|---:|"
    ]

    for result in results:

        lines.append(
            f"| {result['retriever']} "
            f"| {format_metric(result['precision_at_k'])} "
            f"| {format_metric(result['recall_at_k'])} "
            f"| {format_metric(result['mrr'])} "
            f"| {result['evaluation_time_seconds']:.4f} |"
        )

    return "\n".join(lines)


# --------------------------------------------------
# 6. GENERATE OBSERVATIONS
# --------------------------------------------------

def generate_observations(chunking_results, retrieval_results):

    observations = []

    if chunking_results:

        best_chunking = max(
            chunking_results,
            key=lambda item: item["mrr"]
        )

        observations.append(
            f"- The highest chunking MRR was achieved by "
            f"**{best_chunking['strategy']}** "
            f"({best_chunking['mrr']:.4f})."
        )

        fastest_chunking = min(
            chunking_results,
            key=lambda item: item["indexing_time_seconds"]
        )

        observations.append(
            f"- The fastest measured chunking/indexing run was "
            f"**{fastest_chunking['strategy']}** "
            f"({fastest_chunking['indexing_time_seconds']:.4f} seconds)."
        )

    if retrieval_results:

        best_retriever = max(
            retrieval_results,
            key=lambda item: item["mrr"]
        )

        observations.append(
            f"- The highest retrieval MRR was achieved by "
            f"**{best_retriever['retriever']}** "
            f"({best_retriever['mrr']:.4f})."
        )

        fastest_retriever = min(
            retrieval_results,
            key=lambda item: item["evaluation_time_seconds"]
        )

        observations.append(
            f"- The fastest measured retrieval evaluation was "
            f"**{fastest_retriever['retriever']}** "
            f"({fastest_retriever['evaluation_time_seconds']:.4f} seconds)."
        )

    return "\n".join(observations)


# --------------------------------------------------
# 7. BUILD FINAL MARKDOWN REPORT
# --------------------------------------------------

def generate_report():

    print("Loading experiment results...")

    chunking_results = load_json_file(CHUNKING_FILE)
    retrieval_results = load_json_file(RETRIEVAL_FILE)

    if not chunking_results:
        raise ValueError("Chunking experiment results are empty.")

    if not retrieval_results:
        raise ValueError("Retrieval experiment results are empty.")

    chunking_table = generate_chunking_table(chunking_results)

    retrieval_table = generate_retrieval_table(retrieval_results)

    observations = generate_observations(
        chunking_results,
        retrieval_results
    )

    report = f"""# RAG Data Ingestion Pipeline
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

{chunking_table}

### 3. Retrieval Strategy Evaluation

The following retrieval approaches were compared:

- FAISS vector retrieval
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- Parent-Child retrieval

#### Experimental Results

{retrieval_table}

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

{observations}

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
"""

    # Save the report
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        file.write(report)

    print("\n" + "=" * 55)
    print("FINAL EVALUATION REPORT GENERATED")
    print("=" * 55)

    print(f"\nOutput file: {OUTPUT_FILE}")


if __name__ == "__main__":
    generate_report()
