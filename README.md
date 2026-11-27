# VectorLab

A small Python project to work with vectors and build a mini vector search
engine. I made it to learn the math used in Machine Learning and NLP.

No NumPy for the calculations: everything is written in Python.

## What I wanted to learn

- What vectors and dimensions are
- How to code the formulas myself
- How a vector search ranks documents
- How to handle bad inputs and write tests

## Math

| Operation | Formula |
| --- | --- |
| Add / subtract | `a[i] ± b[i]` |
| Dot product | `a · b = Σ a[i] × b[i]` |
| Norm | `‖a‖ = √(Σ a[i]²)` |
| Cosine similarity | `(a · b) / (‖a‖ × ‖b‖)` |
| Cosine distance | `1 - cosine similarity` |
| Euclidean distance | `‖a - b‖` |

Cosine only looks at the direction of vectors, Euclidean distance also looks
at their length. Cosine is not defined for a zero vector (division by zero).

## Install

You need Python 3.11+.

```bash
git clone https://github.com/arthurlbrr/vectorlab.git
cd vectorlab
python -m venv .venv
.venv\Scripts\Activate.ps1 
pip install -r requirements.txt
```

## Usage

```python
from src.vector_operations import cosine_similarity, find_most_similar
from src.search_engine import VectorStore

cosine_similarity([1, 0], [0, 1])                # 0.0
find_most_similar([1, 0], [[0, 1], [5, 1]])      # ([5, 1], 0.98...)

store = VectorStore()
store.add("Chiens", [0.95, 0.9, 0.1, 0.0])
store.add("Voitures", [0.05, 0.4, 0.95, 0.0])
results = store.search([0.93, 0.92, 0.07, 0.0], k=2)
```

Wrong types raise `TypeError`. Wrong values (empty vector, NaN, infinity,
different dimensions, empty collection...) raise `ValueError`.

## Demo and tests

```bash
python examples/demo.py
python -m pytest
```

Example output (`chiens` = dogs, `chats` = cats, `voitures` = cars):

```text
Query: "animaux domestiques"

Results:

1. Chiens
   Similarity: 0.9995
2. Chats
   Similarity: 0.9994
3. Voitures
   Similarity: 0.3558
```

I also compared my results with NumPy:

```bash
pip install -r requirements-dev.txt
python examples/compare_with_numpy.py
```

## Limits

- The vectors are made up by hand, they are not real embeddings
- Everything stays in memory
- Search checks every document, so it is slow on big data
