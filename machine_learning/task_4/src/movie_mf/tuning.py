import pandas as pd
from sklearn.metrics import make_scorer, root_mean_squared_error
from sklearn.model_selection import GridSearchCV

from movie_mf.evaluation import cross_validator
from movie_mf.model import FEATURES, MatrixFactorization

N_FEATURES = (1, 2, 3, 5, 8, 10, 12, 15, 20, 50)
REGULARIZATIONS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0)
MEAN_NORMALIZATION = (True, False)


def search(ratings: pd.DataFrame, n_folds: int = 5) -> GridSearchCV:
    grid = GridSearchCV(
        MatrixFactorization(),
        param_grid={
            "n_features": list(N_FEATURES),
            "regularization": list(REGULARIZATIONS),
            "mean_normalization": list(MEAN_NORMALIZATION),
        },
        scoring={"accuracy": "accuracy", "rmse": make_scorer(root_mean_squared_error)},
        refit="accuracy",
        cv=cross_validator(ratings["user_id"], n_folds),
        n_jobs=-1,
    )
    return grid.fit(ratings[FEATURES], ratings["rating"])


def results_table(grid: GridSearchCV) -> pd.DataFrame:
    rows = pd.DataFrame(grid.cv_results_)
    table = pd.DataFrame(
        {
            "n_features": rows["param_n_features"],
            "regularization": rows["param_regularization"],
            "mean_normalization": rows["param_mean_normalization"],
            "accuracy": rows["mean_test_accuracy"],
            "accuracy_std": rows["std_test_accuracy"],
            "rmse": rows["mean_test_rmse"],
        }
    )
    return table.sort_values(
        ["accuracy", "rmse", "n_features"], ascending=[False, True, True], kind="mergesort", ignore_index=True
    )
