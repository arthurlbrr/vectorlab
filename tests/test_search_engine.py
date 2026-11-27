"""Tests for the search engine."""

import math

import pytest

from src.search_engine import VectorStore


@pytest.fixture
def store() -> VectorStore:
    store = VectorStore()
    store.add("east", [1, 0])
    store.add("far east", [10, 0])
    store.add("north", [0, 1])
    store.add("west", [-1, 0])
    return store


def titles(results):
    return [result.document.title for result in results]


def test_add_increases_length(store):
    assert len(store) == 4


def test_vector_is_copied():
    store = VectorStore()
    vector = [1, 2]
    store.add("doc", vector)
    vector[0] = 99
    assert store.search([1, 2])[0].document.vector == (1, 2)


def test_cosine_search_ignores_length(store):
    results = store.search([2, 0], k=2)
    assert titles(results) == ["east", "far east"]
    assert [r.similarity for r in results] == pytest.approx([1, 1])
    assert [r.distance for r in results] == pytest.approx([0, 0])


def test_euclidean_search_uses_length(store):
    results = store.search([1, 0], k=4, metric="euclidean")
    assert titles(results) == ["east", "north", "west", "far east"]
    assert [r.distance for r in results] == pytest.approx([0, math.sqrt(2), 2, 9])
    assert all(r.similarity is None for r in results)


def test_k_larger_than_store_returns_everything(store):
    assert len(store.search([1, 0], k=100)) == 4


def test_default_k_is_three(store):
    assert len(store.search([1, 0])) == 3


@pytest.mark.parametrize(
    "title, vector, error",
    [
        (3, [1, 0], TypeError),
        ("  ", [1, 0], ValueError),
        ("east", [1, 1], ValueError), 
        ("zero", [0, 0], ValueError),
        ("3d", [1, 0, 0], ValueError),
        ("empty", [], ValueError),
        ("text", ["a", "b"], TypeError),
        ("nan", [math.nan, 1], ValueError),
    ],
)
def test_add_invalid_document(store, title, vector, error):
    with pytest.raises(error):
        store.add(title, vector)
    assert len(store) == 4


@pytest.mark.parametrize(
    "query, kwargs, error",
    [
        ([1, 0], {"k": 0}, ValueError),
        ([1, 0], {"k": 1.5}, TypeError),
        ([1, 0], {"k": True}, TypeError),
        ([1, 0], {"metric": "manhattan"}, ValueError),
        ([1, 0, 0], {}, ValueError),
        ([1, 0, 0], {"metric": "euclidean"}, ValueError),
        ([0, 0], {}, ValueError),
        (["a", 0], {}, TypeError),
    ],
)
def test_search_invalid_input(store, query, kwargs, error):
    with pytest.raises(error):
        store.search(query, **kwargs)


def test_search_empty_store():
    with pytest.raises(ValueError, match="empty store"):
        VectorStore().search([1, 0])
