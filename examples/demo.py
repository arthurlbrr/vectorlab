"""Demo with made-up vectors (not real embeddings).

Run: python examples/demo.py
"""

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.search_engine import VectorStore
from src.vector_operations import cosine_similarity, find_most_similar, vector_norm

DOCUMENTS = {
    "Chats": [0.9, 0.95, 0.05, 0.0],
    "Chiens": [0.95, 0.9, 0.1, 0.0],
    "Voitures": [0.05, 0.4, 0.95, 0.0],
    "Avions": [0.0, 0.05, 0.9, 0.95],
}

LONG_DOCUMENT = ("Encyclopedie des chiens", [4.75, 4.5, 0.5, 0.0])

QUERIES = {
    "animaux domestiques": [0.93, 0.92, 0.07, 0.0],
    "transport aerien": [0.0, 0.0, 0.8, 1.0],
}


def title(text: str) -> None:
    """Print a title."""
    print(f"\n=== {text} ===")


def show_vectors() -> None:
    """Show vectors and norms."""
    title("Vectors and norms")
    for name, vector in DOCUMENTS.items():
        print(f"{name:<24} {str(vector):<24} norm = {vector_norm(vector):.3f}")


def show_similarities() -> None:
    """Compare documents two by two."""
    title("Cosine similarity between documents")
    for (name_a, a), (name_b, b) in combinations(DOCUMENTS.items(), 2):
        print(f"{name_a:<10} / {name_b:<24} {cosine_similarity(a, b):.3f}")


def show_most_similar() -> None:
    """Best match for each query."""
    title("Most similar vector")
    names = list(DOCUMENTS)
    vectors = list(DOCUMENTS.values())
    for query, query_vector in QUERIES.items():
        best, score = find_most_similar(query_vector, vectors)
        print(f'"{query}" -> {names[vectors.index(best)]} (similarity {score:.3f})')


def build_store() -> VectorStore:
    """Put the documents in a store."""
    store = VectorStore()
    for name, vector in DOCUMENTS.items():
        store.add(name, vector)
    return store


def show_search(store: VectorStore) -> None:
    """Top 3 for each query."""
    title("Top 3 search (cosine)")
    for query, query_vector in QUERIES.items():
        print(f'\nQuery: "{query}"\n\nResults:\n')
        for rank, result in enumerate(store.search(query_vector, k=3), start=1):
            print(f"{rank}. {result.document.title}")
            print(f"   Similarity: {result.similarity:.4f}")


def show_comparison(store: VectorStore) -> None:
    """Cosine vs euclidean with a long document."""
    title("Cosine distance vs Euclidean distance")
    name, vector = LONG_DOCUMENT
    store.add(name, vector)
    print(f'New document: "{name}" = {vector} (5 x "Chiens")')
    for query, query_vector in QUERIES.items():
        by_cosine = store.search(query_vector, k=len(store), metric="cosine")
        by_euclidean = store.search(query_vector, k=len(store), metric="euclidean")

        print(f'\nQuery: "{query}"')
        print(f"{'Rank':<6}{'Cosine distance':<34}{'Euclidean distance'}")
        for rank, (c, e) in enumerate(zip(by_cosine, by_euclidean), start=1):
            left = f"{c.document.title} ({c.distance:.4f})"
            right = f"{e.document.title} ({e.distance:.4f})"
            print(f"{rank:<6}{left:<34}{right}")

    print(
        "\nCosine distance only looks at direction, so the long dog document has the"
        "\nsame score as \"Chiens\". Euclidean distance also looks at length, so the"
        "\nlong document ends up far away."
    )


def main() -> None:
    """Run everything."""
    print("VectorLab demo (made-up vectors, not real embeddings)")
    print("Dimensions: [animal, domestic, transport, flies]")
    show_vectors()
    show_similarities()
    show_most_similar()
    store = build_store()
    show_search(store)
    show_comparison(store)


if __name__ == "__main__":
    main()
