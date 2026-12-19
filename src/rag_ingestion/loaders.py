from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from .models import Document

def load_txt(file_path: str | Path) -> list[Document]:
    """Load a plain-text file."""

    path = Path(file_path)

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError(f"Empty text file: {path}")

    return [
        Document(
            content=text,
            metadata={
                "source": path.name,
                "file_path": str(path.resolve()),
                "file_type": "txt",
            },
        )
    ]

def load_pdf(file_path: str | Path) -> list[Document]:
    """Load a PDF and preserve its page information."""

    path = Path(file_path)
    reader = PdfReader(str(path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        documents.append(
            Document(
                content=text,
                metadata={
                    "source": path.name,
                    "file_path": str(path.resolve()),
                    "file_type": "pdf",
                    "page": page_number,
                },
            )
        )

    if not documents:
        raise ValueError(
            f"No extractable text found in PDF: {path}"
        )

    return documents

def load_docx(file_path: str | Path) -> list[Document]:
    """Load text from a Word document."""

    path = Path(file_path)
    word_document = DocxDocument(str(path))

    paragraphs = [
        paragraph.text
        for paragraph in word_document.paragraphs
        if paragraph.text.strip()
    ]

    text = "\n\n".join(paragraphs)

    if not text.strip():
        raise ValueError(f"No extractable text in DOCX: {path}")

    return [
        Document(
            content=text,
            metadata={
                "source": path.name,
                "file_path": str(path.resolve()),
                "file_type": "docx",
            },
        )
    ]

def load_document(file_path: str | Path) -> list[Document]:
    """Automatically select the appropriate document loader."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    extension = path.suffix.lower()

    loaders = {
        ".txt": load_txt,
        ".pdf": load_pdf,
        ".docx": load_docx,
    }

    if extension not in loaders:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return loaders[extension](path)

def load_documents_from_directory(directory_path: str | Path) -> list[Document]:

    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    documents = []

    supported_extensions = {".txt", ".pdf", ".docx"}

    for file_path in sorted(directory.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        loaded_documents = load_document(file_path)

        documents.extend(loaded_documents)

    return documents