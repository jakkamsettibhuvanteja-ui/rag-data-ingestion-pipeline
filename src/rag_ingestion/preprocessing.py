
import re
import unicodedata

from .models import Document

from typing import Literal

def normalize_newlines(text: str) -> str:
    """
    Convert different newline formats into standard Unix newlines.
    """

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text


def remove_control_characters(text: str) -> str:
    """
    Remove unwanted control characters while preserving
    tabs and newline characters.
    """

    cleaned_text = []

    for character in text:

        if character in ("\n", "\t"):
            cleaned_text.append(character)

        elif unicodedata.category(character) != "Cc":
            cleaned_text.append(character)

    return "".join(cleaned_text)


def normalize_unicode(
    text: str,
    normalization_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFKC"
) -> str:
    """
    Normalize Unicode characters.

    Supported forms: NFC, NFD, NFKC and NFKD.
    """

    return unicodedata.normalize(
        normalization_form,
        text
    )


def normalize_whitespace(text: str) -> str:
    """
    Normalize spaces and tabs while preserving paragraph boundaries.
    """

    # Remove spaces and tabs at the beginning/end of lines.
    lines = [
        line.strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Replace multiple spaces or tabs within lines with one space.
    text = re.sub(r"[ \t]+", " ", text)

    # Replace three or more consecutive newlines with two.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_text(
    text: str,
    apply_unicode_normalization: bool = False
) -> str:
    """
    Apply the complete text-cleaning process.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    text = normalize_newlines(text)

    text = remove_control_characters(text)

    if apply_unicode_normalization:
        text = normalize_unicode(text)

    text = normalize_whitespace(text)

    return text


def preprocess_document(
    document: Document,
    apply_unicode_normalization: bool = False
) -> Document:
    """
    Clean a document while preserving its metadata.
    """

    cleaned_content = clean_text(
        document.content,
        apply_unicode_normalization=apply_unicode_normalization
    )

    if not cleaned_content:
        raise ValueError(
            f"Document contains no usable text: "
            f"{document.metadata.get('source', 'unknown')}"
        )

    return Document(
        content=cleaned_content,
        metadata=document.metadata.copy()
    )


def preprocess_documents(
    documents: list[Document],
    apply_unicode_normalization: bool = False
) -> list[Document]:
    """
    Preprocess multiple documents.
    """

    processed_documents = []

    for document in documents:

        processed_document = preprocess_document(
            document,
            apply_unicode_normalization=apply_unicode_normalization
        )

        processed_documents.append(processed_document)

    return processed_documents
