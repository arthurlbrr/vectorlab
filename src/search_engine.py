"""Mini vector search engine."""

from dataclasses import dataclass

from .vector_operations import (
    Vector,
    cosine_similarity,
    euclidean_distance,
    vector_norm,
)

METRICS = ("cosine", "euclidean")

@dataclass
class Document:
    """A title and its vector."""

    title: str
    vector: tuple[float, ...]


@dataclass
class SearchResult:
    """A document found by a search. Smaller distance = closer."""

    document: Document
    distance: float
    similarity: float | None = None 


class VectorStore:
    """Keeps documents in memory."""

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._dimension: int | None = None

    def __len__(self) -> int:
        return len(self._documents)

    def add(self, title: str, vector: Vector) -> None:
        """Add a document. All vectors must have the same size."""
        if not isinstance(title, str):
            raise TypeError("title must be a string")
        if not title.strip():
            raise ValueError("title is blank")
        if title in self._documents:
            raise ValueError(f"{title!r} already exists")
        if vector_norm(vector) == 0:
            raise ValueError("zero vector is not allowed")
        if self._dimension is not None and len(vector) != self._dimension:
            raise ValueError(f"dimension mismatch: {len(vector)} != {self._dimension}")

        self._dimension = len(vector)
        self._documents[title] = Document(title, tuple(vector))

    def search(
        self, query_vector: Vector, k: int = 3, metric: str = "cosine"
    ) -> list[SearchResult]:
        """Return the k closest documents, best first."""
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 1:
            raise ValueError("k must be at least 1")
        if metric not in METRICS:
            raise ValueError(f"unknown metric: {metric!r}")
        if not self._documents:
            raise ValueError("cannot search an empty store")

        results = []
        for document in self._documents.values():
            if metric == "cosine":
                similarity = cosine_similarity(query_vector, document.vector)
                results.append(SearchResult(document, 1.0 - similarity, similarity))
            else:
                distance = euclidean_distance(query_vector, document.vector)
                results.append(SearchResult(document, distance))

        results.sort(key=lambda result: result.distance)
        return results[:k]
