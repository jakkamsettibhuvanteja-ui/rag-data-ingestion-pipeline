
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_ingestion.models import Chunk
from rag_ingestion.vector_store import FAISSVectorStore


def main():

    # Step 1: Create sample document chunks.
    chunks = [
        Chunk(
            content="Python is a high-level programming language.",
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
            content="FAISS is a library for efficient similarity search.",
            metadata={"source": "faiss.txt", "chunk_id": 3},
        ),
    ]

    # Step 2: Initialize the vector store.
    store = FAISSVectorStore()

    # Step 3: Generate embeddings and add them to FAISS.
    print("Adding document chunks to FAISS...")
    store.add_chunks(chunks)

    print("Total vectors stored:", store.index.ntotal)

    # Step 4: Search using a natural-language question.
    query = "How can computers learn from data?"

    print("\nSearching for:", query)

    results = store.search(query, top_k=3)

    # Step 5: Display retrieved chunks.
    print("\nRetrieved results:")

    for rank, (chunk, score) in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Similarity score: {score:.4f}")
        print(f"Source: {chunk.metadata['source']}")
        print(f"Content: {chunk.content}")

    # Step 6: Save the vector store.
    save_directory = PROJECT_ROOT / "data" / "processed" / "faiss_store"

    store.save(save_directory)

    print("\nVector store saved successfully!")

    # Step 7: Load the saved vector store.
    loaded_store = FAISSVectorStore.load(save_directory)

    print("Loaded vectors:", loaded_store.index.ntotal)

    # Step 8: Search again using the loaded index.
    loaded_results = loaded_store.search(query, top_k=2)

    print("\nSearch after loading:")

    for rank, (chunk, score) in enumerate(loaded_results, start=1):
        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print(f"Content: {chunk.content}")

    assert loaded_store.index.ntotal == len(chunks)
    assert len(loaded_results) == 2

    print("\nFAISS vector store test completed successfully!")


if __name__ == "__main__":
    main()
