import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")

from rag_ingestion.loaders import load_documents_from_directory
from rag_ingestion.preprocessing import preprocess_documents
from rag_ingestion.chunking import chunk_documents
from rag_ingestion.semantic_chunking import semantic_chunk_document
from rag_ingestion.vector_store import FAISSVectorStore
from rag_ingestion.evaluation import evaluate_retriever


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
QUERY_FILE = RAW_DIR / "evaluation_queries.json"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


def load_evaluation_queries():

    with QUERY_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def create_chunks(documents, strategy):

    if strategy == "semantic":

        all_chunks = []

        for document in documents:

            chunks = semantic_chunk_document(
                document,
                similarity_threshold=0.65,
                max_chunk_size=500,
            )

            all_chunks.extend(chunks)

        return all_chunks

    return chunk_documents(
        documents=documents,
        strategy=strategy,
        chunk_size=500,
        overlap=50,
    )


def run_experiment():

    print("Loading documents...")

    documents = load_documents_from_directory(RAW_DIR)

    documents = preprocess_documents(documents)

    test_cases = load_evaluation_queries()

    strategies = [
        "fixed",
        "sentence",
        "paragraph",
        "recursive",
        "semantic",
    ]

    report_path = REPORT_DIR / "chunking_experiment.json"

    # Load previous successful results if available.
    if report_path.exists():

        with report_path.open("r", encoding="utf-8") as file:
            results = json.load(file)

    else:
        results = []

    # Identify strategies already completed.
    completed_strategies = {
        result["strategy"]
        for result in results
    }

    print("\nPreviously completed strategies:", completed_strategies)

    for strategy in strategies:

        if strategy in completed_strategies:

            print(f"\nSkipping {strategy}: already completed.")
            continue

        print(f"\nRunning strategy: {strategy}")

        try:

            chunks = create_chunks(documents, strategy)

            print(f"Chunks created: {len(chunks)}")

            vector_store = FAISSVectorStore()

            start_time = time.perf_counter()

            vector_store.add_chunks(chunks)

            indexing_time = time.perf_counter() - start_time

            start_time = time.perf_counter()

            metrics = evaluate_retriever(
                vector_store,
                test_cases,
                k=3,
            )

            evaluation_time = time.perf_counter() - start_time

            result = {
                "strategy": strategy,
                "number_of_chunks": len(chunks),
                "average_chunk_length": (
                    sum(len(chunk.content) for chunk in chunks) / len(chunks)
                    if chunks else 0
                ),
                "indexing_time_seconds": round(indexing_time, 4),
                "evaluation_time_seconds": round(evaluation_time, 4),
                **metrics,
            }

            results.append(result)

            # Save immediately after each successful strategy.
            with report_path.open("w", encoding="utf-8") as file:
                json.dump(results, file, indent=4)

            print("Evaluation:", result)
            print(f"Saved successful result for: {strategy}")

        except Exception as error:

            print(f"\nStrategy '{strategy}' failed.")
            print(f"Reason: {error}")

            print(
                "\nPreviously completed results are safe. "
                "You can rerun the experiment later."
            )

            break

    print("\n" + "=" * 55)
    print("CHUNKING EXPERIMENT SUMMARY")
    print("=" * 55)

    for result in results:
        print(
            f"{result['strategy']}: "
            f"Precision={result['precision_at_k']:.4f}, "
            f"Recall={result['recall_at_k']:.4f}, "
            f"MRR={result['mrr']:.4f}"
        )

    print(f"\nReport location: {report_path}")

if __name__ == "__main__":
    run_experiment()