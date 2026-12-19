import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from movie_mf.config import LEARNING_RATE, N_ITERATIONS, RANDOM_STATE, RATING_MAX, RATING_MIN

FEATURES = ["user_id", "movie_id"]


def round_rating(values: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(np.asarray(values, dtype=float) + 0.5), RATING_MIN, RATING_MAX).astype(int)


class RatingMatrix:
    def __init__(self, frame: pd.DataFrame) -> None:
        table = frame.pivot(index="movie_id", columns="user_id", values="rating").sort_index().sort_index(axis=1)
        self.movie_index = pd.Series(np.arange(len(table.index)), index=table.index)
        self.user_index = pd.Series(np.arange(len(table.columns)), index=table.columns)
        values = table.to_numpy(dtype=float)
        self.known = ~np.isnan(values)
        self.ratings = np.nan_to_num(values)


class MatrixFactorization(BaseEstimator):
    def __init__(
        self,
        n_features: int = 10,
        regularization: float = 1.0,
        mean_normalization: bool = True,
        learning_rate: float = LEARNING_RATE,
        n_iterations: int = N_ITERATIONS,
        update: str = "alternating",
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_features = n_features
        self.regularization = regularization
        self.mean_normalization = mean_normalization
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.update = update
        self.random_state = random_state

    @staticmethod
    def predict_matrix(X: np.ndarray, P: np.ndarray) -> np.ndarray:
        return P[0] + X @ P[1:]

    def cost(self, X: np.ndarray, P: np.ndarray, Y: np.ndarray, E: np.ndarray) -> float:
        error = (self.predict_matrix(X, P) - Y) * E
        penalty = np.sum(P[1:] ** 2) + np.sum(X**2)
        return 0.5 * float(np.sum(error**2)) + 0.5 * self.regularization * float(penalty)

    def gradient_P(self, X: np.ndarray, P: np.ndarray, Y: np.ndarray, E: np.ndarray) -> np.ndarray:
        error = (self.predict_matrix(X, P) - Y) * E
        grad = np.empty_like(P)
        grad[0] = error.sum(axis=0)
        grad[1:] = X.T @ error + self.regularization * P[1:]
        return grad

    def gradient_X(self, X: np.ndarray, P: np.ndarray, Y: np.ndarray, E: np.ndarray) -> np.ndarray:
        error = (self.predict_matrix(X, P) - Y) * E
        return error @ P[1:].T + self.regularization * X

    def fit(self, X_ids: pd.DataFrame, y: np.ndarray | pd.Series) -> "MatrixFactorization":
        if self.n_features < 1:
            raise ValueError("n_features must be at least 1.")
        if self.update not in ("alternating", "simultaneous"):
            raise ValueError("update must be 'alternating' or 'simultaneous'.")
        frame = pd.DataFrame(
            {
                "user_id": np.asarray(X_ids["user_id"]),
                "movie_id": np.asarray(X_ids["movie_id"]),
                "rating": np.asarray(y),
            }
        )
        self.matrix_ = RatingMatrix(frame)
        E = self.matrix_.known
        n_movies, n_people = E.shape

        self.global_mean_ = float(np.mean(frame["rating"]))
        if self.mean_normalization:
            self.movie_means_ = (self.matrix_.ratings * E).sum(axis=1) / E.sum(axis=1)
        else:
            self.movie_means_ = np.zeros(n_movies)
        Y = (self.matrix_.ratings - self.movie_means_[:, None]) * E

        rng = np.random.default_rng(self.random_state)
        X = rng.normal(0.0, 0.1, size=(n_movies, self.n_features))
        P = rng.normal(0.0, 0.1, size=(self.n_features + 1, n_people))
        P[0] = 0.0

        alpha = self.learning_rate
        self.cost_history_ = [self.cost(X, P, Y, E)]
        for _ in range(self.n_iterations):
            if self.update == "alternating":
                P = P - alpha * self.gradient_P(X, P, Y, E)
                X = X - alpha * self.gradient_X(X, P, Y, E)
            else:
                grad_P, grad_X = self.gradient_P(X, P, Y, E), self.gradient_X(X, P, Y, E)
                P, X = P - alpha * grad_P, X - alpha * grad_X
            self.cost_history_.append(self.cost(X, P, Y, E))
            if not np.isfinite(self.cost_history_[-1]):
                raise FloatingPointError("Gradient descent diverged; lower the learning rate.")
        self.X_, self.P_ = X, P
        return self

    def predict_continuous(self, X_ids: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "P_"):
            raise RuntimeError("Call fit before predict.")
        movies = pd.Series(np.asarray(X_ids["movie_id"])).map(self.matrix_.movie_index)
        users = pd.Series(np.asarray(X_ids["user_id"])).map(self.matrix_.user_index)
        known = (movies.notna() & users.notna()).to_numpy()
        prediction = np.full(len(X_ids), self.global_mean_)
        m = movies[known].to_numpy(dtype=int)
        r = users[known].to_numpy(dtype=int)
        f = self.P_[0, r] + np.sum(self.X_[m] * self.P_[1:, r].T, axis=1)
        prediction[known] = f + self.movie_means_[m]
        return prediction

    def predict(self, X_ids: pd.DataFrame) -> np.ndarray:
        return round_rating(self.predict_continuous(X_ids))


class MovieMeanBaseline(BaseEstimator):
    def fit(self, X_ids: pd.DataFrame, y: np.ndarray | pd.Series) -> "MovieMeanBaseline":
        frame = pd.DataFrame({"movie_id": np.asarray(X_ids["movie_id"]), "rating": np.asarray(y, dtype=float)})
        self.means_ = frame.groupby("movie_id")["rating"].mean()
        self.fallback_ = float(frame["rating"].mean())
        return self

    def predict(self, X_ids: pd.DataFrame) -> np.ndarray:
        means = pd.Series(np.asarray(X_ids["movie_id"])).map(self.means_).fillna(self.fallback_)
        return round_rating(means.to_numpy())


class UserMeanBaseline(BaseEstimator):
    def fit(self, X_ids: pd.DataFrame, y: np.ndarray | pd.Series) -> "UserMeanBaseline":
        frame = pd.DataFrame({"user_id": np.asarray(X_ids["user_id"]), "rating": np.asarray(y, dtype=float)})
        self.means_ = frame.groupby("user_id")["rating"].mean()
        self.fallback_ = float(frame["rating"].mean())
        return self

    def predict(self, X_ids: pd.DataFrame) -> np.ndarray:
        means = pd.Series(np.asarray(X_ids["user_id"])).map(self.means_).fillna(self.fallback_)
        return round_rating(means.to_numpy())
