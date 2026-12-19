
from .vector_store import FAISSVectorStore
from .bm25_store import BM25Retriever
from .models import Chunk


class HybridRetriever:
    """
    Combines FAISS semantic retrieval and BM25 keyword retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
    ):

        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    @staticmethod
    def _chunk_key(chunk: Chunk) -> tuple:
        """
        Create a stable identity for matching chunks
        returned by the two retrieval systems.
        """

        return (
            chunk.content,
            chunk.metadata.get("source"),
            chunk.metadata.get("chunk_id"),
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 10,
    ) -> list[tuple[Chunk, float]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be positive.")

        # Retrieve candidates independently from both systems.
        faiss_results = self.vector_store.search(
            query,
            top_k=candidate_k,
        )

        bm25_results = self.bm25_retriever.search(
            query,
            top_k=candidate_k,
        )

        # Store the accumulated RRF score for each chunk.
        fused_scores = {}
        chunk_lookup = {}

        # Process FAISS rankings.
        for rank, (chunk, original_score) in enumerate(
            faiss_results,
            start=1,
        ):

            key = self._chunk_key(chunk)

            rrf_score = 1 / (self.rrf_k + rank)

            fused_scores[key] = fused_scores.get(key, 0.0) + rrf_score

            chunk_lookup[key] = chunk

        # Process BM25 rankings.
        for rank, (chunk, original_score) in enumerate(
            bm25_results,
            start=1,
        ):

            key = self._chunk_key(chunk)

            rrf_score = 1 / (self.rrf_k + rank)

            fused_scores[key] = fused_scores.get(key, 0.0) + rrf_score

            chunk_lookup[key] = chunk

        # Sort by combined RRF score.
        ranked_results = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        # Return the requested number of results.
        return [
            (chunk_lookup[key], score)
            for key, score in ranked_results[:top_k]
        ]
