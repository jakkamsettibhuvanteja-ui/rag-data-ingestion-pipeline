
from pathlib import Path

from .models import Chunk
from .loaders import load_document
from .preprocessing import preprocess_documents
from .chunking import chunk_documents

from .semantic_chunking import semantic_chunk_document

def ingest_file(
    file_path: str | Path,
    strategy: str = "recursive",
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:

    documents = load_document(file_path)

    processed_documents = preprocess_documents(documents)

    if strategy == "semantic":

        chunks = []

        for document in processed_documents:

            document_chunks = semantic_chunk_document(
                document,
                similarity_threshold=0.65,
                max_chunk_size=chunk_size,
            )

            chunks.extend(document_chunks)

        return chunks

    return chunk_documents(
        documents=processed_documents,
        strategy=strategy,
        chunk_size=chunk_size,
        overlap=overlap,
    )