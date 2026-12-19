
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_ingestion.models import Document
from rag_ingestion.parent_child_retriever import ParentChildRetriever


def main():

    # Step 1: Create sample documents.
    documents = [
        Document(
            content="""
            Machine learning is a branch of artificial intelligence.

            It enables computers to learn from data without being
            explicitly programmed for every task.

            Machine learning algorithms identify patterns in data
            and use those patterns to make predictions.

            Supervised learning uses labeled training data.
            Unsupervised learning identifies hidden patterns.
            Reinforcement learning uses rewards and penalties.

            Deep learning is a subset of machine learning.
            It uses neural networks containing multiple layers.

            Neural networks are inspired by the structure of
            biological nervous systems.
            """,
            metadata={"source": "ml_guide.txt"},
        ),
        Document(
            content="""
            Python is a high-level programming language.

            It is widely used in artificial intelligence,
            data science, automation and web development.

            Python provides libraries such as NumPy, Pandas,
            Scikit-learn and TensorFlow.

            NumPy supports numerical computation.
            Pandas supports data manipulation.
            Scikit-learn provides machine learning algorithms.
            TensorFlow supports deep learning applications.
            """,
            metadata={"source": "python_guide.txt"},
        ),
    ]

    # Step 2: Initialize the parent-child retriever.
    retriever = ParentChildRetriever(
        parent_chunk_size=1000,
        parent_overlap=100,
        child_chunk_size=250,
        child_overlap=40,
    )

    # Step 3: Build parent and child chunks.
    print("Building parent-child index...")

    retriever.build_index(documents)

    print("Total parent chunks:", len(retriever.parents))
    print("Total child chunks:", len(retriever.children))
    print("Indexed child vectors:", retriever.index.ntotal)

    assert len(retriever.parents) > 0
    assert len(retriever.children) > 0
    assert retriever.index.ntotal == len(retriever.children)

    # Step 4: Display a few parent-child relationships.
    print("\nParent-child relationships:")

    for child in retriever.children[:5]:

        print(
            f"{child.metadata['child_id']} "
            f"-> {child.metadata['parent_id']}"
        )

    # Step 5: Search using a natural-language query.
    query = "How do computers learn from data?"

    print("\nSearching for:", query)

    results = retriever.search(
        query=query,
        top_k=3,
        candidate_k=5,
    )

    assert len(results) > 0

    print("\nRetrieved parent chunks:")

    for rank, (parent, score) in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Similarity score: {score:.4f}")
        print(f"Parent ID: {parent.metadata['parent_id']}")
        print(f"Source: {parent.metadata['source']}")
        print(f"Content:\n{parent.content}")

    # Step 6: Verify that returned results are parents.
    for parent, score in results:

        assert parent.metadata["parent_id"] in retriever.parents
        assert score > 0

    # Step 7: Save the parent-child index.
    save_directory = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "parent_child_store"
    )

    retriever.save(save_directory)

    print("\nParent-child index saved successfully!")

    # Step 8: Load the saved index.
    loaded_retriever = ParentChildRetriever.load(save_directory)

    print(
        "Loaded parent chunks:",
        len(loaded_retriever.parents),
    )

    print(
        "Loaded child chunks:",
        len(loaded_retriever.children),
    )

    # Step 9: Search using the loaded index.
    loaded_results = loaded_retriever.search(
        query=query,
        top_k=2,
        candidate_k=5,
    )

    assert len(loaded_results) > 0
    assert loaded_retriever.index.ntotal == len(
        loaded_retriever.children
    )

    print("\nSearch after loading:")

    for rank, (parent, score) in enumerate(
        loaded_results,
        start=1,
    ):
        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print(f"Parent ID: {parent.metadata['parent_id']}")
        print(f"Content:\n{parent.content}")

    print("\nAll parent-child retrieval tests passed!")


if __name__ == "__main__":
    main()
