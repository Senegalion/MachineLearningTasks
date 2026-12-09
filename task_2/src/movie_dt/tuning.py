import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit

from movie_dt.evaluation import per_user_folds
from movie_dt.features import TabularFeatures
from movie_dt.model import ModelConfig, PerUserClassifier
from movie_dt.tree import ForestConfig, TreeConfig

FEATURES = ["user_id", "movie_id"]

TREE_MAX_DEPTHS = (1, 2, 3, 4, 6)
TREE_MIN_SAMPLES_SPLITS = (4, 8, 16, 32, 48)
TREE_MIN_SAMPLES_LEAVES = (2, 4, 8, 16, 24)
TREE_MIN_IMPURITY_DECREASES = (1e-4, 1e-2)

FOREST_MAX_DEPTHS = (2, 4, 6, 8)
FOREST_MIN_SAMPLES_SPLITS = (4, 8, 16)
FOREST_MIN_SAMPLES_LEAVES = (2, 4, 8)
FOREST_N_ESTIMATORS = (20, 40, 80)
FOREST_MAX_FEATURES = ("sqrt",)

TREE_PARAM_COLUMNS = ("max_depth", "min_samples_split", "min_samples_leaf", "min_impurity_decrease")
FOREST_PARAM_COLUMNS = ("max_depth", "min_samples_split", "min_samples_leaf", "n_estimators", "max_features")


class _PerUserEstimator(BaseEstimator):
    """Scikit-learn estimator adapter around PerUserClassifier for GridSearchCV."""

    def __init__(
        self,
        content: TabularFeatures | None = None,
        kind: str = "tree",
        max_depth: int = 2,
        min_samples_split: int = 32,
        min_samples_leaf: int = 16,
        min_impurity_decrease: float = 1e-4,
        n_estimators: int = 40,
        max_features: str | None = None,
    ) -> None:
        self.content = content
        self.kind = kind
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.n_estimators = n_estimators
        self.max_features = max_features

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "_PerUserEstimator":
        if self.content is None:
            raise ValueError("content must be provided.")
        frame = pd.DataFrame(
            {
                "user_id": X["user_id"].to_numpy(),
                "movie_id": X["movie_id"].to_numpy(),
                "rating": np.asarray(y, dtype=int),
            }
        )
        if self.kind == "forest":
            model_config = ModelConfig(
                kind="forest",
                forest=ForestConfig(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    min_impurity_decrease=self.min_impurity_decrease,
                    n_estimators=self.n_estimators,
                    max_features=self.max_features,
                ),
            )
        else:
            model_config = ModelConfig(
                kind="tree",
                tree=TreeConfig(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    min_impurity_decrease=self.min_impurity_decrease,
                    max_features=self.max_features,
                ),
            )
        self.classifier_ = PerUserClassifier(self.content, model_config).fit(frame)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classifier_.predict(X).to_numpy()


def cross_validator(ratings: pd.DataFrame, n_folds: int = 5) -> PredefinedSplit:
    """Reuse per-user folds so grid search splits match cross_validate."""
    return PredefinedSplit(per_user_folds(ratings, n_folds).to_numpy())


def _tree_param_grid() -> list[dict[str, list]]:
    return [
        {
            "max_depth": list(TREE_MAX_DEPTHS),
            "min_samples_split": [split],
            "min_samples_leaf": [leaf],
            "min_impurity_decrease": list(TREE_MIN_IMPURITY_DECREASES),
        }
        for split in TREE_MIN_SAMPLES_SPLITS
        for leaf in TREE_MIN_SAMPLES_LEAVES
        # A node with fewer than 2*leaf samples can never produce two valid leaves.
        if split >= 2 * leaf
    ]


def _forest_param_grid() -> list[dict[str, list]]:
    return [
        {
            "max_depth": list(FOREST_MAX_DEPTHS),
            "min_samples_split": [split],
            "min_samples_leaf": [leaf],
            "n_estimators": list(FOREST_N_ESTIMATORS),
            "max_features": list(FOREST_MAX_FEATURES),
        }
        for split in FOREST_MIN_SAMPLES_SPLITS
        for leaf in FOREST_MIN_SAMPLES_LEAVES
        if split >= 2 * leaf
    ]


def search(kind: str, ratings: pd.DataFrame, content: TabularFeatures, n_folds: int = 5) -> GridSearchCV:
    """Choose decision tree or random forest hyperparameters by exact-match accuracy."""
    if kind == "tree":
        param_grid = _tree_param_grid()
    elif kind == "forest":
        param_grid = _forest_param_grid()
    else:
        raise ValueError(f"Unsupported model kind: {kind!r}")

    grid = GridSearchCV(
        _PerUserEstimator(content=content, kind=kind),
        param_grid=param_grid,
        scoring={"accuracy": "accuracy", "mae": make_scorer(mean_absolute_error)},
        refit="accuracy",
        cv=cross_validator(ratings, n_folds),
        n_jobs=-1,
    )
    return grid.fit(ratings[FEATURES], ratings["rating"])


def results_table(grid: GridSearchCV, kind: str) -> pd.DataFrame:
    rows = pd.DataFrame(grid.cv_results_)
    param_columns = TREE_PARAM_COLUMNS if kind == "tree" else FOREST_PARAM_COLUMNS
    table = pd.DataFrame(
        {
            **{column: rows[f"param_{column}"] for column in param_columns},
            "accuracy": rows["mean_test_accuracy"],
            "accuracy_std": rows["std_test_accuracy"],
            "mae": rows["mean_test_mae"],
        }
    )
    # Rank by highest accuracy, then lowest MAE, breaking remaining ties in favor of simpler models.
    if kind == "tree":
        sort_by = ["accuracy", "mae", "max_depth", "min_samples_leaf", "min_samples_split", "min_impurity_decrease"]
        ascending = [False, True, True, False, False, False]
    else:
        sort_by = ["accuracy", "mae", "max_depth", "n_estimators", "min_samples_leaf", "min_samples_split"]
        ascending = [False, True, True, True, False, False]
    return table.sort_values(sort_by, ascending=ascending, kind="mergesort", ignore_index=True)
