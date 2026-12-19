

import json
import time
import sys
from pathlib import Path

# Find the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Add the project root to Python's module search path
sys.path.insert(0, str(BASE_DIR))

# Import project modules after setting the path
from src.rag_ingestion.vector_store import FAISSVectorStore
from src.rag_ingestion.bm25_store import BM25Retriever
from src.rag_ingestion.hybrid_retriever import HybridRetriever
from src.rag_ingestion.parent_child_retriever import ParentChildRetriever
from src.rag_ingestion.evaluation import evaluate_retriever


# Store directories
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

FAISS_DIR = PROCESSED_DIR / "faiss_store"
BM25_DIR = PROCESSED_DIR / "bm25_store"
PARENT_CHILD_DIR = PROCESSED_DIR / "parent_child_store"

# Evaluation dataset
EVALUATION_FILE = BASE_DIR / "data" / "raw" / "evaluation_queries.json"



def load_evaluation_queries():
    """Load retrieval evaluation queries from JSON."""

    with EVALUATION_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def run_retrieval_experiment():

    print("=" * 60)
    print("RETRIEVAL STRATEGY EXPERIMENT")
    print("=" * 60)

    # Load evaluation queries
    test_cases = load_evaluation_queries()

    print(f"\nEvaluation queries loaded: {len(test_cases)}")

    # Load saved retrieval systems
    print("\nLoading FAISS vector store...")
    vector_store = FAISSVectorStore.load(FAISS_DIR)

    print("Loading BM25 retriever...")
    bm25_retriever = BM25Retriever.load(BM25_DIR)

    print("Loading Parent-Child retriever...")
    parent_child_retriever = ParentChildRetriever.load(PARENT_CHILD_DIR)

    # Initialize hybrid retriever
    print("Initializing Hybrid retriever...")
    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever
    )

    # All retrieval systems
    retrievers = {
        "FAISS": vector_store,
        "BM25": bm25_retriever,
        "Hybrid": hybrid_retriever,
        "Parent-Child": parent_child_retriever
    }

    results = []

    # Evaluate each retrieval approach
    for name, retriever in retrievers.items():

        print("\n" + "-" * 50)
        print(f"Evaluating: {name}")
        print("-" * 50)

        start_time = time.perf_counter()

        metrics = evaluate_retriever(
            retriever=retriever,
            test_cases=test_cases,
            k=3
        )

        evaluation_time = time.perf_counter() - start_time

        result = {
            "retriever": name,
            **metrics,
            "evaluation_time_seconds": round(evaluation_time, 4)
        }

        results.append(result)

        print("Results:")
        print(f"Precision@3: {metrics['precision_at_k']:.4f}")
        print(f"Recall@3:    {metrics['recall_at_k']:.4f}")
        print(f"MRR:         {metrics['mrr']:.4f}")
        print(f"Time:        {evaluation_time:.4f} seconds")

    # Save results
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = REPORT_DIR / "retrieval_experiment.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 60)
    print("RETRIEVAL EXPERIMENT COMPLETED")
    print("=" * 60)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    run_retrieval_experiment()
