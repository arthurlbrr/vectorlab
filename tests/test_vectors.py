"""Tests for the vector operations."""

import math

import pytest

from src.vector_operations import (
    cosine_distance,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    find_most_similar,
    vector_add,
    vector_norm,
    vector_subtract,
)

TWO_VECTOR_FUNCTIONS = [
    vector_add,
    vector_subtract,
    dot_product,
    cosine_similarity,
    cosine_distance,
    euclidean_distance,
]


def test_vector_add():
    assert vector_add([1, 2, 3], [4, 5, 6]) == [5, 7, 9]


def test_vector_subtract():
    assert vector_subtract([5, 7, 9], [1, 2, 3]) == [4, 5, 6]


def test_dot_product():
    assert dot_product([1, 2, 3], [4, 5, 6]) == 32


@pytest.mark.parametrize(
    "vector, expected",
    [([3, 4], 5), ([-3, -4], 5), ([0, 0], 0), ([7], 7), ((1, 2, 2), 3)],
)
def test_vector_norm(vector, expected):
    assert vector_norm(vector) == pytest.approx(expected)


def test_inputs_are_not_modified():
    a, b = [1, 2], [3, 4]
    vector_add(a, b)
    cosine_similarity(a, b)
    assert (a, b) == ([1, 2], [3, 4])


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([1, 0], [1, 0], 1),  # identical
        ([1, 0], [0, 1], 0),  # orthogonal
        ([1, 0], [-1, 0], -1),  # opposite
        ([1, 2, 3], [10, 20, 30], 1),  # same direction different length
    ],
)
def test_cosine_similarity(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected, abs=1e-12)


def test_cosine_similarity_stays_in_range():
    assert -1 <= cosine_similarity([0.1, 0.2, 0.3], [0.1, 0.2, 0.3]) <= 1


@pytest.mark.parametrize(
    "a, b, expected",
    [([1, 0], [1, 0], 0), ([1, 0], [0, 1], 1), ([1, 0], [-1, 0], 2)],
)
def test_cosine_distance(a, b, expected):
    assert cosine_distance(a, b) == pytest.approx(expected)


def test_euclidean_distance():
    assert euclidean_distance([1, 1], [4, 5]) == pytest.approx(5)


def test_numbers_too_large():
    with pytest.raises(ValueError):
        vector_add([1e308], [1e308])
    with pytest.raises(ValueError):
        vector_subtract([1e308], [-1e308])
    with pytest.raises(ValueError):
        dot_product([1e200], [1e200])
    with pytest.raises(ValueError):
        vector_norm([1e200, 1e200])
    with pytest.raises(ValueError):
        cosine_similarity([1e200, 0], [1, 0])


@pytest.mark.parametrize(
    "a, b, error",
    [
        ([], [], ValueError),
        ([1, 2], [1, 2, 3], ValueError),
        ([1, "2"], [1, 2], TypeError),
        ([1, 2], [1, None], TypeError),
        ([True, 1], [1, 2], TypeError),
        ([1j, 1], [1, 2], TypeError),
        ("12", [1, 2], TypeError),
        ([1, 2], None, TypeError),
        ([math.nan, 1], [1, 2], ValueError),
        ([1, 2], [math.inf, 1], ValueError),
        ([-math.inf, 1], [1, 2], ValueError),
    ],
)
def test_invalid_input(a, b, error):
    for function in TWO_VECTOR_FUNCTIONS:
        with pytest.raises(error):
            function(a, b)


@pytest.mark.parametrize(
    "vector, error",
    [([], ValueError), (["a"], TypeError), ([math.nan], ValueError), (5, TypeError)],
)
def test_vector_norm_invalid_input(vector, error):
    with pytest.raises(error):
        vector_norm(vector)


@pytest.mark.parametrize("a, b", [([0, 0], [1, 2]), ([1, 2], [0, 0]), ([0, 0], [0, 0])])
def test_zero_vector_has_no_cosine(a, b):
    with pytest.raises(ValueError, match="zero vector"):
        cosine_similarity(a, b)


def test_find_most_similar():
    vector, score = find_most_similar([1, 0], [[0, 1], [5, 1], [-1, 0]])
    assert vector == [5, 1]
    assert score == pytest.approx(5 / math.sqrt(26))


def test_find_most_similar_tie_keeps_first():
    vector, _ = find_most_similar([1, 0], [[2, 0], [3, 0]])
    assert vector == [2, 0]


def test_find_most_similar_can_return_a_negative_score():
    vector, score = find_most_similar([1, 0], [[-1, 0]])
    assert vector == [-1, 0]
    assert score == pytest.approx(-1)


@pytest.mark.parametrize(
    "query, vectors, error",
    [
        ([1, 0], [], ValueError),
        ([1, 0], None, TypeError),
        ([], [[1, 0]], ValueError),
        ([0, 0], [[1, 0]], ValueError),
        ([1, 0], [[1, 0], [1, 0, 0]], ValueError),
        ([1, 0], [[1, 0], [0, 0]], ValueError),
        ([1, 0], [[1, 0], ["a", 0]], TypeError),
    ],
)
def test_find_most_similar_invalid_input(query, vectors, error):
    with pytest.raises(error):
        find_most_similar(query, vectors)
