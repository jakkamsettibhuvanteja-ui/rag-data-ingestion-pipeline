
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from .models import Chunk


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase word tokens.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:
    """
    Keyword-based document retrieval using BM25Okapi.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):

        if k1 <= 0:
            raise ValueError("k1 must be greater than zero.")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self.k1 = k1
        self.b = b

        self.chunks: list[Chunk] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25 = None

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """
        Tokenize document chunks and build the BM25 index.
        """

        if not chunks:
            raise ValueError("Cannot index an empty chunk list.")

        if not all(
            isinstance(chunk, Chunk) and chunk.content.strip()
            for chunk in chunks
        ):
            raise ValueError("Every item must be a non-empty Chunk.")

        tokenized_documents = [
            tokenize(chunk.content)
            for chunk in chunks
        ]

        if not all(tokenized_documents):
            raise ValueError("A chunk produced no usable tokens.")

        # Preserve the original chunks and their tokenized text.
        self.chunks = list(chunks)
        self.tokenized_corpus = tokenized_documents

        # Build the BM25 index.
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=self.k1,
            b=self.b,
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[tuple[Chunk, float]]:
        """
        Retrieve the top matching chunks using BM25.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.bm25 is None:
            raise ValueError("BM25 index is empty. Add chunks first.")

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        # Calculate BM25 scores for every indexed chunk.
        scores = self.bm25.get_scores(query_tokens)

        # Rank chunks by descending BM25 score.
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            # Ignore chunks with no matching query terms.
            if score <= 0:
                continue

            results.append((self.chunks[index], score))

            if len(results) == top_k:
                break

        return results

    def save(self, directory: str | Path) -> None:
        """
        Save original chunks and BM25 configuration.
        """

        if self.bm25 is None:
            raise ValueError("Cannot save an empty BM25 index.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        data = {
            "k1": self.k1,
            "b": self.b,
            "chunks": [
                {
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                }
                for chunk in self.chunks
            ],
        }

        save_path = directory / "bm25_store.json"

        with save_path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

    @classmethod
    def load(cls, directory: str | Path) -> "BM25Retriever":
        """
        Load saved chunks and rebuild the BM25 index.
        """

        directory = Path(directory)
        save_path = directory / "bm25_store.json"

        if not save_path.exists():
            raise FileNotFoundError("BM25 storage file not found.")

        with save_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        retriever = cls(
            k1=data["k1"],
            b=data["b"],
        )

        chunks = [
            Chunk(
                content=item["content"],
                metadata=item["metadata"],
            )
            for item in data["chunks"]
        ]

        if chunks:
            retriever.add_chunks(chunks)

        return retriever
