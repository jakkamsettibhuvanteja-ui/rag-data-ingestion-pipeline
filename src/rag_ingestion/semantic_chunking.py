import re
import numpy as np

from .models import Document, Chunk
from .embeddings import generate_document_embeddings


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into individual sentences.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def cosine_similarity(vector_a, vector_b) -> float:
    """
    Calculate cosine similarity between two vectors.
    """

    vector_a = np.asarray(vector_a, dtype=np.float32)
    vector_b = np.asarray(vector_b, dtype=np.float32)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(
        np.dot(vector_a, vector_b) / (norm_a * norm_b)
    )


def semantic_chunk_document(
    document: Document,
    similarity_threshold: float = 0.65,
    max_chunk_size: int = 1000,
) -> list[Chunk]:

    if not isinstance(document, Document):
        raise TypeError("Input must be a Document.")

    if not 0 <= similarity_threshold <= 1:
        raise ValueError("Similarity threshold must be between 0 and 1.")

    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive.")

    sentences = split_into_sentences(document.content)

    if not sentences:
        return []

    if len(sentences) == 1:
        return [
            Chunk(
                content=sentences[0],
                metadata={
                    **document.metadata,
                    "chunk_id": 0,
                    "chunking_strategy": "semantic",
                },
            )
        ]

    embeddings = generate_document_embeddings(sentences)

    if len(embeddings) != len(sentences):
        raise ValueError("Sentence and embedding counts do not match.")

    chunks = []
    current_sentences = []
    current_length = 0

    for index, sentence in enumerate(sentences):

        if not current_sentences:
            current_sentences.append(sentence)
            current_length = len(sentence)
            continue

        similarity = cosine_similarity(
            embeddings[index - 1],
            embeddings[index],
        )

        would_exceed_size = (
            current_length + len(sentence) + 1 > max_chunk_size
        )

        if similarity < similarity_threshold or would_exceed_size:

            chunks.append(
                Chunk(
                    content=" ".join(current_sentences),
                    metadata={
                        **document.metadata,
                        "chunk_id": len(chunks),
                        "chunking_strategy": "semantic",
                    },
                )
            )

            current_sentences = [sentence]
            current_length = len(sentence)

        else:
            current_sentences.append(sentence)
            current_length += len(sentence) + 1

    if current_sentences:
        chunks.append(
            Chunk(
                content=" ".join(current_sentences),
                metadata={
                    **document.metadata,
                    "chunk_id": len(chunks),
                    "chunking_strategy": "semantic",
                },
            )
        )

    return chunks