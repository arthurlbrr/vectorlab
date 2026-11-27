"""Vector operations in pure Python."""

import math
from collections.abc import Sequence

Vector = Sequence[float]


def _validate_vector(v: Vector, name: str = "vector") -> None:
    """Check that v is a non-empty list or tuple of finite numbers."""
    if not isinstance(v, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    if len(v) == 0:
        raise ValueError(f"{name} is empty")
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise TypeError(f"{name} must only contain numbers")
        if not math.isfinite(x):
            raise ValueError(f"{name} contains NaN or infinity")


def _validate_same_dimension(a: Vector, b: Vector) -> None:
    """Check both vectors and their size."""
    _validate_vector(a, "a")
    _validate_vector(b, "b")
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")


def _check_result(value: float) -> float:
    """Reject results that are too large (inf or NaN)."""
    if not math.isfinite(value):
        raise ValueError("numbers are too large")
    return value


def vector_add(a: Vector, b: Vector) -> list[float]:
    """Add two vectors."""
    _validate_same_dimension(a, b)
    return [_check_result(x + y) for x, y in zip(a, b)]


def vector_subtract(a: Vector, b: Vector) -> list[float]:
    """Subtract b from a."""
    _validate_same_dimension(a, b)
    return [_check_result(x - y) for x, y in zip(a, b)]


def dot_product(a: Vector, b: Vector) -> float:
    """Dot product of a and b."""
    _validate_same_dimension(a, b)
    return _check_result(sum(x * y for x, y in zip(a, b)))


def vector_norm(a: Vector) -> float:
    """Euclidean norm (length) of a vector."""
    _validate_vector(a, "a")
    norm = math.sqrt(sum(x * x for x in a))
    return _check_result(norm)


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Cosine similarity, between -1 and 1."""
    _validate_same_dimension(a, b)
    norms = vector_norm(a) * vector_norm(b)
    if norms == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    similarity = dot_product(a, b) / norms
    return max(-1.0, min(1.0, similarity))


def cosine_distance(a: Vector, b: Vector) -> float:
    """Cosine distance: 1 - similarity."""
    return 1.0 - cosine_similarity(a, b)


def euclidean_distance(a: Vector, b: Vector) -> float:
    """Distance between two points."""
    return vector_norm(vector_subtract(a, b))


def find_most_similar(
    query_vector: Vector, vectors: Sequence[Vector]
) -> tuple[Vector, float]:
    """Return the most similar vector and its score.

    Raises ValueError if the list is empty. On a tie, the first one wins.
    """
    if not isinstance(vectors, (list, tuple)):
        raise TypeError("vectors must be a list or tuple")
    if len(vectors) == 0:
        raise ValueError("vectors is empty")

    best_vector = vectors[0]
    best_score = -2.0 
    for vector in vectors:
        score = cosine_similarity(query_vector, vector)
        if score > best_score:
            best_vector = vector
            best_score = score
    return best_vector, best_score
