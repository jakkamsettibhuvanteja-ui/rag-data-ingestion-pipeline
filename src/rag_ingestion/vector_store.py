
import json
from pathlib import Path

import faiss
import numpy as np

from .models import Chunk
from .embeddings import (
    generate_document_embeddings,
    generate_query_embedding,
    EMBEDDING_DIMENSIONS,
)


class FAISSVectorStore:
    """
    Stores document chunk embeddings in a FAISS index
    and retrieves relevant chunks using semantic similarity.
    """

    def __init__(self):
        # Create an exact inner-product similarity index.
        self.index = faiss.IndexFlatIP(EMBEDDING_DIMENSIONS)

        # Keep the original text and metadata alongside vectors.
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """
        Generate embeddings for chunks and add them to FAISS.
        """

        if not chunks:
            raise ValueError("Cannot add an empty chunk list.")

        if not all(
            isinstance(chunk, Chunk) and chunk.content.strip()
            for chunk in chunks
        ):
            raise ValueError("Every item must be a non-empty Chunk.")

        # Extract text from each Chunk object.
        texts = [chunk.content for chunk in chunks]

        # Generate one embedding for every text.
        vectors = generate_document_embeddings(texts)

        # FAISS expects a NumPy array of float32 values.
        vector_array = np.asarray(vectors, dtype=np.float32)

        # Confirm that vectors have the expected dimensions.
        if vector_array.shape != (len(chunks), EMBEDDING_DIMENSIONS):
            raise ValueError("Unexpected embedding dimensions.")

        # Normalize vectors for cosine similarity using inner product.
        faiss.normalize_L2(vector_array)

        # Add vectors to the FAISS index.
        self.index.add(vector_array)

        # Preserve the corresponding original chunks.
        self.chunks.extend(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[tuple[Chunk, float]]:
        """
        Retrieve the top_k most similar document chunks.
        """

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index.ntotal == 0:
            raise ValueError("FAISS index is empty. Add chunks first.")

        # Convert the user's question into an embedding.
        query_vector = generate_query_embedding(query)

        # Convert it into a float32 NumPy array.
        query_array = np.asarray(
            [query_vector],
            dtype=np.float32,
        )

        # Normalize the query vector.
        faiss.normalize_L2(query_array)

        # Search for the nearest vectors.
        scores, indices = self.index.search(
            query_array,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index_position in zip(scores[0], indices[0]):

            if index_position == -1:
                continue

            # Retrieve the original chunk using its index position.
            chunk = self.chunks[int(index_position)]

            results.append((chunk, float(score)))

        return results

    def save(self, directory: str | Path) -> None:
        """
        Save the FAISS index and chunk information to disk.
        """

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / "faiss.index"
        chunks_path = directory / "chunks.json"

        # Save the vector index.
        faiss.write_index(self.index, str(index_path))

        # Save original chunk content and metadata.
        chunk_data = [
            {
                "content": chunk.content,
                "metadata": chunk.metadata,
            }
            for chunk in self.chunks
        ]

        with chunks_path.open("w", encoding="utf-8") as file:
            json.dump(
                chunk_data,
                file,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        """
        Load a previously saved FAISS index and its chunks.
        """

        directory = Path(directory)

        index_path = directory / "faiss.index"
        chunks_path = directory / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                "FAISS index or chunk metadata file not found."
            )

        store = cls()

        # Load the saved FAISS index.
        store.index = faiss.read_index(str(index_path))

        # Load original chunk information.
        with chunks_path.open("r", encoding="utf-8") as file:
            chunk_data = json.load(file)

        store.chunks = [
            Chunk(
                content=item["content"],
                metadata=item["metadata"],
            )
            for item in chunk_data
        ]

        if store.index.ntotal != len(store.chunks):
            raise ValueError(
                "FAISS index and saved chunk metadata are inconsistent."
            )

        return store
