
from .models import Document, Chunk


def fixed_size_chunking(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    """
    Split document content into fixed-size character chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    text = document.content

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(text), step):

        end = min(start + chunk_size, len(text))

        chunk_text = text[start:end]

        if not chunk_text.strip():
            continue

        metadata = document.metadata.copy()

        metadata.update({
            "chunk_index": len(chunks),
            "chunking_strategy": "fixed_size",
            "chunk_size": chunk_size,
            "overlap": overlap,
            "start_char": start,
            "end_char": end,
        })

        chunks.append(
            Chunk(
                content=chunk_text,
                metadata=metadata,
            )
        )

        if end == len(text):
            break

    return chunks


import re


def split_sentences(text: str) -> list[str]:
    """
    Split text into sentences using a basic punctuation-based rule.
    """

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def sentence_chunking(
    document: Document,
    chunk_size: int = 500,
) -> list[Chunk]:
    """
    Group complete sentences into chunks of approximately
    the specified character size.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    sentences = split_sentences(document.content)

    chunks = []

    current_sentences = []
    current_length = 0

    def save_chunk():

        if not current_sentences:
            return

        content = " ".join(current_sentences)

        metadata = document.metadata.copy()

        metadata.update({
            "chunk_index": len(chunks),
            "chunking_strategy": "sentence",
            "chunk_size": chunk_size,
            "actual_length": len(content),
        })

        chunks.append(
            Chunk(
                content=content,
                metadata=metadata,
            )
        )

    for sentence in sentences:

        sentence_length = len(sentence)

        additional_length = (
            sentence_length
            if not current_sentences
            else sentence_length + 1
        )

        if (
            current_sentences
            and current_length + additional_length > chunk_size
        ):
            save_chunk()

            current_sentences = []
            current_length = 0

        # Handle an individual sentence longer than the limit.
        if sentence_length > chunk_size:

            if current_sentences:
                save_chunk()
                current_sentences = []
                current_length = 0

            long_document = Document(
                content=sentence,
                metadata=document.metadata.copy(),
            )

            long_chunks = fixed_size_chunking(
                long_document,
                chunk_size=chunk_size,
                overlap=0,
            )

            for long_chunk in long_chunks:

                long_chunk.metadata.update({
                    "chunk_index": len(chunks),
                    "chunking_strategy": "sentence_long_fallback",
                })

                chunks.append(long_chunk)

            continue

        current_sentences.append(sentence)
        current_length += additional_length

    save_chunk()

    return chunks


def paragraph_chunking(
    document: Document,
    chunk_size: int = 500,
) -> list[Chunk]:
    """
    Group complete paragraphs into chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    paragraphs = [
        paragraph.strip()
        for paragraph in document.content.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []

    current_paragraphs = []
    current_length = 0

    def save_chunk():

        if not current_paragraphs:
            return

        content = "\n\n".join(current_paragraphs)

        metadata = document.metadata.copy()

        metadata.update({
            "chunk_index": len(chunks),
            "chunking_strategy": "paragraph",
            "chunk_size": chunk_size,
            "actual_length": len(content),
        })

        chunks.append(
            Chunk(
                content=content,
                metadata=metadata,
            )
        )

    for paragraph in paragraphs:

        paragraph_length = len(paragraph)

        additional_length = (
            paragraph_length
            if not current_paragraphs
            else paragraph_length + 2
        )

        if (
            current_paragraphs
            and current_length + additional_length > chunk_size
        ):
            save_chunk()

            current_paragraphs = []
            current_length = 0

        # Split an oversized paragraph if it cannot fit.
        if paragraph_length > chunk_size:

            if current_paragraphs:
                save_chunk()
                current_paragraphs = []
                current_length = 0

            oversized_document = Document(
                content=paragraph,
                metadata=document.metadata.copy(),
            )

            oversized_chunks = fixed_size_chunking(
                oversized_document,
                chunk_size=chunk_size,
                overlap=0,
            )

            for oversized_chunk in oversized_chunks:

                oversized_chunk.metadata.update({
                    "chunk_index": len(chunks),
                    "chunking_strategy": "paragraph_long_fallback",
                })

                chunks.append(oversized_chunk)

            continue

        current_paragraphs.append(paragraph)
        current_length += additional_length

    save_chunk()

    return chunks


from langchain_text_splitters import RecursiveCharacterTextSplitter


def recursive_chunking(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    """
    Split document content recursively using structural separators.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            " ",
            "",
        ],
        keep_separator=True,
    )

    text_chunks = splitter.split_text(document.content)

    chunks = []

    for index, text in enumerate(text_chunks):

        metadata = document.metadata.copy()

        metadata.update({
            "chunk_index": index,
            "chunking_strategy": "recursive",
            "chunk_size": chunk_size,
            "overlap": overlap,
            "actual_length": len(text),
        })

        chunks.append(
            Chunk(
                content=text,
                metadata=metadata,
            )
        )

    return chunks


def chunk_document(
    document: Document,
    strategy: str = "recursive",
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    """
    Select a chunking strategy for a document.
    """

    strategies = {
        "fixed": lambda: fixed_size_chunking(
            document,
            chunk_size,
            overlap,
        ),

        "sentence": lambda: sentence_chunking(
            document,
            chunk_size,
        ),

        "paragraph": lambda: paragraph_chunking(
            document,
            chunk_size,
        ),

        "recursive": lambda: recursive_chunking(
            document,
            chunk_size,
            overlap,
        ),
    }

    if strategy not in strategies:
        raise ValueError(
            f"Unsupported strategy: {strategy}. "
            f"Choose from {list(strategies)}"
        )

    return strategies[strategy]()


def chunk_documents(
    documents: list[Document],
    strategy: str = "recursive",
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    """
    Apply the selected chunking strategy to multiple documents.
    """

    all_chunks = []

    for document in documents:

        document_chunks = chunk_document(
            document=document,
            strategy=strategy,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        all_chunks.extend(document_chunks)

    return all_chunks
