from src.rag_ingestion.vector_store import FAISSVectorStore
from src.rag_ingestion.bm25_store import BM25Retriever
from src.rag_ingestion.hybrid_retriever import HybridRetriever
from src.rag_ingestion.parent_child_retriever import ParentChildRetriever


# --------------------------------------------------
# 1. LOAD RETRIEVERS
# --------------------------------------------------

print("Loading retrieval systems...")

vector_store = FAISSVectorStore.load(
    "data/processed/faiss_store"
)

bm25_retriever = BM25Retriever.load(
    "data/processed/bm25_store"
)

hybrid_retriever = HybridRetriever(
    vector_store=vector_store,
    bm25_retriever=bm25_retriever,
)

parent_child_retriever = ParentChildRetriever.load(
    "data/processed/parent_child_store"
)


# --------------------------------------------------
# 2. DEFINE QUERY
# --------------------------------------------------

query = "How do computers learn from data?"

TOP_K = 3


# --------------------------------------------------
# 3. SEARCH USING FAISS
# --------------------------------------------------

print("\n" + "=" * 60)
print("FAISS VECTOR RETRIEVAL")
print("=" * 60)

faiss_results = vector_store.search(
    query,
    top_k=TOP_K,
)

for rank, (chunk, score) in enumerate(faiss_results, start=1):

    print(f"\nRank: {rank}")
    print(f"Score: {score:.4f}")
    print(f"Source: {chunk.metadata.get('source')}")
    print(f"Content: {chunk.content}")


# --------------------------------------------------
# 4. SEARCH USING BM25
# --------------------------------------------------

print("\n" + "=" * 60)
print("BM25 KEYWORD RETRIEVAL")
print("=" * 60)

bm25_results = bm25_retriever.search(
    query,
    top_k=TOP_K,
)

for rank, (chunk, score) in enumerate(bm25_results, start=1):

    print(f"\nRank: {rank}")
    print(f"Score: {score:.4f}")
    print(f"Source: {chunk.metadata.get('source')}")
    print(f"Content: {chunk.content}")


# --------------------------------------------------
# 5. SEARCH USING HYBRID RETRIEVAL
# --------------------------------------------------

print("\n" + "=" * 60)
print("HYBRID RETRIEVAL")
print("=" * 60)

hybrid_results = hybrid_retriever.search(
    query,
    top_k=TOP_K,
    candidate_k=10,
)

for rank, (chunk, score) in enumerate(hybrid_results, start=1):

    print(f"\nRank: {rank}")
    print(f"RRF Score: {score:.6f}")
    print(f"Source: {chunk.metadata.get('source')}")
    print(f"Content: {chunk.content}")


# --------------------------------------------------
# 6. SEARCH USING PARENT-CHILD RETRIEVAL
# --------------------------------------------------

print("\n" + "=" * 60)
print("PARENT-CHILD RETRIEVAL")
print("=" * 60)

parent_results = parent_child_retriever.search(
    query,
    top_k=TOP_K,
    candidate_k=10,
)

for rank, (chunk, score) in enumerate(parent_results, start=1):

    print(f"\nRank: {rank}")
    print(f"Score: {score:.4f}")
    print(f"Source: {chunk.metadata.get('source')}")
    print(f"Parent ID: {chunk.metadata.get('parent_id')}")
    print(f"Content: {chunk.content}")


print("\nComparison completed!")