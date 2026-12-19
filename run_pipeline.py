from pathlib import Path

from src.rag_ingestion.loaders import load_documents_from_directory
from src.rag_ingestion.preprocessing import preprocess_documents
from src.rag_ingestion.chunking import chunk_documents

from src.rag_ingestion.vector_store import FAISSVectorStore
from src.rag_ingestion.bm25_store import BM25Retriever
from src.rag_ingestion.parent_child_retriever import ParentChildRetriever


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

RAW_DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


# --------------------------------------------------
# 2. LOAD DOCUMENTS
# --------------------------------------------------

print("\nSTEP 1: Loading documents...")

documents = load_documents_from_directory(RAW_DATA_DIR)

print(f"Documents loaded: {len(documents)}")


# --------------------------------------------------
# 3. PREPROCESS DOCUMENTS
# --------------------------------------------------

print("\nSTEP 2: Preprocessing documents...")

processed_documents = preprocess_documents(documents)

print(f"Documents preprocessed: {len(processed_documents)}")


# --------------------------------------------------
# 4. CHUNK DOCUMENTS
# --------------------------------------------------

print("\nSTEP 3: Creating chunks...")

chunks = chunk_documents(
    documents=processed_documents,
    strategy="recursive",
    chunk_size=500,
    overlap=50,
)

print(f"Total chunks created: {len(chunks)}")


# --------------------------------------------------
# 5. BUILD FAISS VECTOR STORE
# --------------------------------------------------

print("\nSTEP 4: Building FAISS vector store...")

vector_store = FAISSVectorStore()

vector_store.add_chunks(chunks)

vector_store.save(PROCESSED_DIR / "faiss_store")

print("FAISS vector store saved.")


# --------------------------------------------------
# 6. BUILD BM25 INDEX
# --------------------------------------------------

print("\nSTEP 5: Building BM25 index...")

bm25_retriever = BM25Retriever()

bm25_retriever.add_chunks(chunks)

bm25_retriever.save(PROCESSED_DIR / "bm25_store")

print("BM25 index saved.")


# --------------------------------------------------
# 7. BUILD PARENT-CHILD INDEX
# --------------------------------------------------

print("\nSTEP 6: Building parent-child index...")

parent_child_retriever = ParentChildRetriever(
    parent_chunk_size=1000,
    parent_overlap=100,
    child_chunk_size=250,
    child_overlap=40,
)

parent_child_retriever.build_index(processed_documents)

parent_child_retriever.save(
    PROCESSED_DIR / "parent_child_store"
)

print("Parent-child index saved.")


# --------------------------------------------------
# 8. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 50)
print("INGESTION PIPELINE COMPLETED")
print("=" * 50)

print(f"Documents loaded: {len(documents)}")
print(f"Documents preprocessed: {len(processed_documents)}")
print(f"Chunks generated: {len(chunks)}")

print("\nSaved stores:")
print("- FAISS: data/processed/faiss_store")
print("- BM25: data/processed/bm25_store")
print("- Parent-child: data/processed/parent_child_store")