
import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from pydantic import SecretStr

# Load environment variables from the project's .env file.
load_dotenv()


EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768


def get_embedding_model(task_type: str = "RETRIEVAL_DOCUMENT"):
    """
    Initialize and return Google's Gemini embedding model.

    task_type determines how the text will be used:
    - RETRIEVAL_DOCUMENT: text stored in our knowledge base.
    - RETRIEVAL_QUERY: a user's search question.
    """

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. "
            "Add it to your project's .env file."
        )

    if task_type not in ("RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"):
        raise ValueError("Unsupported embedding task type.")

    embedding_model = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=SecretStr(api_key),
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIMENSIONS,
    )

    return embedding_model


def generate_document_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for document chunks.
    Each input text produces one numerical vector.
    """

    if not texts:
        return []

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Every input must be a non-empty string.")

    embedding_model = get_embedding_model("RETRIEVAL_DOCUMENT")

    vectors = embedding_model.embed_documents(texts)

    return vectors


def generate_query_embedding(query: str) -> list[float]:
    """
    Generate an embedding for a user's search query.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    embedding_model = get_embedding_model("RETRIEVAL_QUERY")

    vector = embedding_model.embed_query(query)

    return vector
