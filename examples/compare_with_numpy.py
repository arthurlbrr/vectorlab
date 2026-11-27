"""Compare my results with NumPy.

Run: python examples/compare_with_numpy.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
except ImportError:
    sys.exit("NumPy is not installed. Run: pip install -r requirements-dev.txt")

from src import vector_operations as vo

TRIALS = 1000


def check(name: str, ours: object, theirs: object) -> None:
    """Stop if the results differ."""
    if not np.allclose(ours, theirs, rtol=1e-9, atol=1e-9):
        sys.exit(f"MISMATCH in {name}: {ours} != {theirs}")


def main() -> None:
    """Test many random vectors."""
    rng = random.Random(42)
    for _ in range(TRIALS):
        size = rng.randint(1, 50)
        a = [rng.uniform(-100, 100) for _ in range(size)]
        b = [rng.uniform(-100, 100) for _ in range(size)]
        x, y = np.array(a), np.array(b)
        cosine = np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

        check("vector_add", vo.vector_add(a, b), x + y)
        check("vector_subtract", vo.vector_subtract(a, b), x - y)
        check("dot_product", vo.dot_product(a, b), np.dot(x, y))
        check("vector_norm", vo.vector_norm(a), np.linalg.norm(x))
        check("cosine_similarity", vo.cosine_similarity(a, b), cosine)
        check("cosine_distance", vo.cosine_distance(a, b), 1 - cosine)
        check("euclidean_distance", vo.euclidean_distance(a, b), np.linalg.norm(x - y))

        candidates = [[rng.uniform(-100, 100) for _ in range(size)] for _ in range(5)]
        _, score = vo.find_most_similar(a, candidates)
        expected = max(
            np.dot(x, c) / (np.linalg.norm(x) * np.linalg.norm(c))
            for c in np.array(candidates)
        )
        if not math.isclose(score, expected, abs_tol=1e-9):
            sys.exit(f"MISMATCH in find_most_similar: {score} != {expected}")

    print(f"OK: all operations match NumPy on {TRIALS} random cases.")


if __name__ == "__main__":
    main()
