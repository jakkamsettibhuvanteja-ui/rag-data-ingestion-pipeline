
import json
from pathlib import Path

import faiss
import numpy as np

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .models import Document, Chunk
from .embeddings import (
    generate_document_embeddings,
    generate_query_embedding,
    EMBEDDING_DIMENSIONS,
)


class ParentChildRetriever:
    """
    Retrieves small child chunks using FAISS and returns
    their corresponding larger parent chunks.
    """

    def __init__(
        self,
        parent_chunk_size: int = 1000,
        parent_overlap: int = 100,
        child_chunk_size: int = 250,
        child_overlap: int = 40,
    ):

        if parent_chunk_size <= 0 or child_chunk_size <= 0:
            raise ValueError("Chunk sizes must be positive.")

        if not 0 <= parent_overlap < parent_chunk_size:
            raise ValueError("Invalid parent overlap.")

        if not 0 <= child_overlap < child_chunk_size:
            raise ValueError("Invalid child overlap.")

        if child_chunk_size > parent_chunk_size:
            raise ValueError(
                "Child chunk size should not exceed parent chunk size."
            )

        self.parent_chunk_size = parent_chunk_size
        self.parent_overlap = parent_overlap
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap

        # Split original documents into larger parent chunks.
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_overlap,
            add_start_index=True,
        )

        # Split every parent into smaller child chunks.
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_overlap,
            add_start_index=True,
        )

        # Exact cosine-similarity index.
        self.index = faiss.IndexFlatIP(EMBEDDING_DIMENSIONS)

        # Store parent chunks using their IDs.
        self.parents: dict[str, Chunk] = {}

        # Keep child chunks in the same order as FAISS vectors.
        self.children: list[Chunk] = []

    def build_index(self, documents: list[Document]) -> None:
        """
        Build parent chunks, child chunks and the FAISS index.
        """

        if not documents:
            raise ValueError("No documents provided.")

        if self.index.ntotal > 0 or self.children or self.parents:
            raise ValueError(
                "This retriever already contains data. "
                "Create a new instance to build another index."
            )

        child_chunks = []
        parent_counter = 0
        child_counter = 0

        for document_number, document in enumerate(documents):

            if not isinstance(document, Document):
                raise TypeError("All inputs must be Document objects.")

            if not document.content.strip():
                continue

            # Create larger parent sections.
            parent_texts = self.parent_splitter.split_text(
                document.content
            )

            for parent_text in parent_texts:

                parent_id = f"parent_{parent_counter}"

                parent_chunk = Chunk(
                    content=parent_text,
                    metadata={
                        **document.metadata,
                        "parent_id": parent_id,
                        "parent_number": parent_counter,
                        "document_number": document_number,
                    },
                )

                self.parents[parent_id] = parent_chunk

                # Split this parent into smaller children.
                child_texts = self.child_splitter.split_text(
                    parent_text
                )

                for child_text in child_texts:

                    child_chunk = Chunk(
                        content=child_text,
                        metadata={
                            **document.metadata,
                            "child_id": f"child_{child_counter}",
                            "parent_id": parent_id,
                            "child_number": child_counter,
                        },
                    )

                    child_chunks.append(child_chunk)

                    child_counter += 1

                parent_counter += 1

        if not child_chunks:
            raise ValueError("No usable child chunks were created.")

        # Generate embeddings only for children.
        child_texts = [
            child.content for child in child_chunks
        ]

        vectors = generate_document_embeddings(child_texts)

        vector_array = np.asarray(
            vectors,
            dtype=np.float32,
        )

        if vector_array.shape != (
            len(child_chunks),
            EMBEDDING_DIMENSIONS,
        ):
            raise ValueError("Unexpected embedding dimensions.")

        faiss.normalize_L2(vector_array)

        self.index.add(vector_array)

        # Preserve vector-to-child positional alignment.
        self.children = child_chunks

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        """
        Search child vectors and return unique parent chunks.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be positive.")

        if self.index.ntotal == 0:
            raise ValueError("Parent-child index is empty.")

        # Embed the user's query.
        query_vector = generate_query_embedding(query)

        query_array = np.asarray(
            [query_vector],
            dtype=np.float32,
        )

        faiss.normalize_L2(query_array)

        # Search the child chunks.
        scores, indices = self.index.search(
            query_array,
            min(candidate_k, self.index.ntotal),
        )

        # Deduplicate parent results.
        parent_scores = {}

        for score, child_index in zip(scores[0], indices[0]):

            if child_index == -1:
                continue

            child = self.children[int(child_index)]

            parent_id = child.metadata["parent_id"]

            # Keep the highest child similarity for each parent.
            parent_scores[parent_id] = max(
                parent_scores.get(parent_id, float("-inf")),
                float(score),
            )

        ranked_parent_ids = sorted(
            parent_scores,
            key=lambda parent_id: parent_scores[parent_id],
            reverse=True,
        )

        results = []

        for parent_id in ranked_parent_ids[:top_k]:

            parent_chunk = self.parents[parent_id]

            results.append(
                (parent_chunk, parent_scores[parent_id])
            )

        return results

    def save(self, directory: str | Path) -> None:
        """
        Save FAISS vectors, parents, children and configuration.
        """

        if self.index.ntotal == 0:
            raise ValueError("Cannot save an empty index.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "parent_child.index"),
        )

        data = {
            "configuration": {
                "parent_chunk_size": self.parent_chunk_size,
                "parent_overlap": self.parent_overlap,
                "child_chunk_size": self.child_chunk_size,
                "child_overlap": self.child_overlap,
            },
            "parents": {
                parent_id: {
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                }
                for parent_id, chunk in self.parents.items()
            },
            "children": [
                {
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                }
                for chunk in self.children
            ],
        }

        with (directory / "parent_child.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

    @classmethod
    def load(cls, directory: str | Path) -> "ParentChildRetriever":
        """
        Load the saved parent-child index.
        """

        directory = Path(directory)

        index_path = directory / "parent_child.index"
        data_path = directory / "parent_child.json"

        if not index_path.exists() or not data_path.exists():
            raise FileNotFoundError(
                "Parent-child storage files not found."
            )

        with data_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        config = data["configuration"]

        retriever = cls(
            parent_chunk_size=config["parent_chunk_size"],
            parent_overlap=config["parent_overlap"],
            child_chunk_size=config["child_chunk_size"],
            child_overlap=config["child_overlap"],
        )

        retriever.index = faiss.read_index(str(index_path))

        retriever.parents = {
            parent_id: Chunk(
                content=item["content"],
                metadata=item["metadata"],
            )
            for parent_id, item in data["parents"].items()
        }

        retriever.children = [
            Chunk(
                content=item["content"],
                metadata=item["metadata"],
            )
            for item in data["children"]
        ]

        if retriever.index.ntotal != len(retriever.children):
            raise ValueError(
                "FAISS index and child chunks are inconsistent."
            )

        for child in retriever.children:
            if child.metadata["parent_id"] not in retriever.parents:
                raise ValueError(
                    "A child references a missing parent."
                )

        return retriever
