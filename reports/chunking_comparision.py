
import sys
import statistics

sys.path.insert(0, "src")

from rag_ingestion.models import Document

from rag_ingestion.chunking import chunk_document


with open(
    "data/raw/sample.txt",
    "r",
    encoding="utf-8"
) as file:

    text = file.read()


document = Document(
    content=text,
    metadata={
        "source": "sample.txt",
        "file_type": "txt",
    },
)


strategies = [
    "fixed",
    "sentence",
    "paragraph",
    "recursive",
]

results = []

for strategy in strategies:

    chunks = chunk_document(
        document=document,
        strategy=strategy,
        chunk_size=150,
        overlap=30,
    )

    lengths = [
        len(chunk.content)
        for chunk in chunks
    ]

    results.append({
        "strategy": strategy,
        "chunk_count": len(chunks),
        "average_length": (
            round(statistics.mean(lengths), 2)
            if lengths else 0
        ),
        "minimum_length": min(lengths) if lengths else 0,
        "maximum_length": max(lengths) if lengths else 0,
        "oversized_chunks": sum(
            length > 150 for length in lengths
        ),
    })


print("\nCHUNKING STRATEGY COMPARISON")
print("=" * 85)

print(
    f"{'Strategy':<15}"
    f"{'Chunks':<12}"
    f"{'Average':<12}"
    f"{'Minimum':<12}"
    f"{'Maximum':<12}"
    f"{'Oversized':<12}"
)

print("-" * 85)

for result in results:

    print(
        f"{result['strategy']:<15}"
        f"{result['chunk_count']:<12}"
        f"{result['average_length']:<12}"
        f"{result['minimum_length']:<12}"
        f"{result['maximum_length']:<12}"
        f"{result['oversized_chunks']:<12}"
    )
