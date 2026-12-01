import numpy as np
import pandas as pd

from movie_mf.model import FEATURES, MatrixFactorization


def small_problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, 6, size=(6, 5)).astype(float)
    E = rng.random((6, 5)) < 0.7
    X = rng.normal(size=(6, 3))
    P = rng.normal(size=(4, 5))
    return X, P, Y * E, E


def numerical_gradient(function, array: np.ndarray, step: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + step
        plus = function()
        array[index] = original - step
        minus = function()
        array[index] = original
        grad[index] = (plus - minus) / (2 * step)
    return grad


def test_gradients_match_cost():
    model = MatrixFactorization(regularization=0.7)
    X, P, Y, E = small_problem()
    expected_P = numerical_gradient(lambda: model.cost(X, P, Y, E), P)
    expected_X = numerical_gradient(lambda: model.cost(X, P, Y, E), X)
    np.testing.assert_allclose(model.gradient_P(X, P, Y, E), expected_P, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(model.gradient_X(X, P, Y, E), expected_X, rtol=1e-5, atol=1e-6)


def test_missing_ratings_do_not_affect_cost():
    model = MatrixFactorization(regularization=0.0)
    X, P, Y, E = small_problem()
    changed = Y.copy()
    changed[~E] = 5.0
    assert model.cost(X, P, Y, E) == model.cost(X, P, changed, E)


def toy_ratings() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(15, 2))
    P = rng.normal(size=(2, 20))
    rows = [
        {"user_id": r, "movie_id": m, "rating": int(np.clip(np.round(2.5 + X[m] @ P[:, r]), 0, 5))}
        for m in range(15)
        for r in range(20)
    ]
    return pd.DataFrame(rows)


def test_cost_decreases_and_predictions_are_ratings():
    ratings = toy_ratings()
    for update in ("alternating", "simultaneous"):
        model = MatrixFactorization(n_features=2, regularization=0.1, n_iterations=500, update=update)
        model.fit(ratings[FEATURES], ratings["rating"])
        assert np.all(np.diff(model.cost_history_) <= 1e-9)
        predicted = model.predict(ratings[FEATURES])
        assert set(np.unique(predicted)) <= set(range(6))
        assert np.mean(predicted == ratings["rating"]) > 0.8


def test_fit_is_reproducible():
    ratings = toy_ratings()
    first = MatrixFactorization(n_features=2, n_iterations=100).fit(ratings[FEATURES], ratings["rating"])
    second = MatrixFactorization(n_features=2, n_iterations=100).fit(ratings[FEATURES], ratings["rating"])
    np.testing.assert_array_equal(first.X_, second.X_)
