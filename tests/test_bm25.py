
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_ingestion.models import Chunk
from rag_ingestion.bm25_store import BM25Retriever, tokenize


def main():

    # Test 1: Tokenization.
    print("Testing tokenization...")

    tokens = tokenize("Python is a Programming Language!")

    print("Tokens:", tokens)

    assert tokens == [
        "python",
        "is",
        "a",
        "programming",
        "language",
    ]

    # Test 2: Create document chunks.
    chunks = [
        Chunk(
            content="Python is a popular programming language.",
            metadata={"source": "python.txt", "chunk_id": 0},
        ),
        Chunk(
            content="Machine learning enables computers to learn from data.",
            metadata={"source": "ml.txt", "chunk_id": 1},
        ),
        Chunk(
            content="Deep learning uses neural networks with multiple layers.",
            metadata={"source": "dl.txt", "chunk_id": 2},
        ),
        Chunk(
            content="FAISS performs efficient vector similarity search.",
            metadata={"source": "faiss.txt", "chunk_id": 3},
        ),
    ]

    # Test 3: Build the BM25 index.
    retriever = BM25Retriever()

    print("\nBuilding BM25 index...")

    retriever.add_chunks(chunks)

    print("Indexed chunks:", len(retriever.chunks))

    # Test 4: Search.
    query = "machine learning data"

    print("\nSearching for:", query)

    results = retriever.search(query, top_k=3)

    assert len(results) > 0

    print("\nRetrieved results:")

    for rank, (chunk, score) in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"BM25 score: {score:.4f}")
        print(f"Source: {chunk.metadata['source']}")
        print(f"Content: {chunk.content}")

    # The most relevant chunk should be the ML document.
    assert results[0][0].metadata["source"] == "ml.txt"

    # Test 5: A query with no matching terms.
    no_match_results = retriever.search(
        "xyznonexistentword",
        top_k=3,
    )

    assert no_match_results == []

    # Test 6: Save the BM25 data.
    save_directory = (
        PROJECT_ROOT / "data" / "processed" / "bm25_store"
    )

    retriever.save(save_directory)

    print("\nBM25 data saved successfully!")

    # Test 7: Load the saved data.
    loaded_retriever = BM25Retriever.load(save_directory)

    assert len(loaded_retriever.chunks) == len(chunks)

    # Test 8: Search after loading.
    loaded_results = loaded_retriever.search(
        query,
        top_k=2,
    )

    assert len(loaded_results) >= 1
    assert loaded_results[0][0].metadata["source"] == "ml.txt"

    print("Loaded BM25 index successfully!")

    print("\nAll BM25 tests passed!")


if __name__ == "__main__":
    main()
