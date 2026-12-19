
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_ingestion.vector_store import FAISSVectorStore
from rag_ingestion.bm25_store import BM25Retriever
from rag_ingestion.hybrid_retriever import HybridRetriever


def main():

    # Step 1: Load the saved FAISS vector store.
    faiss_directory = (
        PROJECT_ROOT / "data" / "processed" / "faiss_store"
    )

    vector_store = FAISSVectorStore.load(faiss_directory)

    # Step 2: Load the saved BM25 retriever.
    bm25_directory = (
        PROJECT_ROOT / "data" / "processed" / "bm25_store"
    )

    bm25_retriever = BM25Retriever.load(bm25_directory)

    # Step 3: Initialize the hybrid retriever.
    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        rrf_k=60,
    )

    # Step 4: Search.
    query = "How can computers learn from data?"

    print("Hybrid search query:", query)

    results = hybrid_retriever.search(
        query=query,
        top_k=3,
        candidate_k=4,
    )

    # Step 5: Display the final rankings.
    print("\nHybrid retrieval results:")

    for rank, (chunk, score) in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"RRF score: {score:.6f}")
        print(f"Source: {chunk.metadata['source']}")
        print(f"Content: {chunk.content}")

    # Step 6: Basic validation.
    assert len(results) > 0

    assert results[0][0].metadata["source"] == "ml.txt"

    assert all(score > 0 for _, score in results)

    print("\nAll hybrid retrieval tests passed!")


if __name__ == "__main__":
    main()
