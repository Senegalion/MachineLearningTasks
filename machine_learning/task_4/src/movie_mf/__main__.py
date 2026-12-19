import argparse
import logging
from pathlib import Path

import pandas as pd

from movie_mf import config, data
from movie_mf.evaluation import cross_validate
from movie_mf.model import FEATURES, MatrixFactorization, MovieMeanBaseline, UserMeanBaseline
from movie_mf.tuning import results_table, search

logger = logging.getLogger("movie_mf")

SELECTED = {
    "n_features": config.SELECTED_N_FEATURES,
    "regularization": config.SELECTED_REGULARIZATION,
    "mean_normalization": config.SELECTED_MEAN_NORMALIZATION,
}
MODELS = {
    "matrix-factorization": lambda: MatrixFactorization(**SELECTED),
    "movie-mean": MovieMeanBaseline,
    "user-mean": UserMeanBaseline,
}


def evaluate(args: argparse.Namespace) -> None:
    train = data.load_train()
    summary = {}
    for name in args.only or list(MODELS):
        logger.info("Evaluating %s", name)
        scores = cross_validate(MODELS[name], train, n_folds=args.folds)
        summary[name] = scores.mean().to_dict() | {"accuracy_std": float(scores["accuracy"].std())}
    report = pd.DataFrame(summary).T[["accuracy", "accuracy_std", "accuracy_pm1", "mae", "rmse"]]
    print(report.round(4).to_string())


def tune(args: argparse.Namespace) -> None:
    grid = search(data.load_train(), n_folds=args.folds)
    table = results_table(grid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.round(4).to_string(index=False))
    logger.info("Best configuration: %s", grid.best_params_)
    logger.info("Saved %d configurations to %s", len(table), args.output)


def predict(args: argparse.Namespace) -> None:
    train = data.load_train()
    model = MatrixFactorization(**SELECTED).fit(train[FEATURES], train["rating"])
    logger.info("Final cost Q = %.2f after %d iterations", model.cost_history_[-1], model.n_iterations)
    task = data.load_task()
    predictions = pd.Series(model.predict(task[FEATURES]), index=task.index)
    data.save_submission(task, predictions, args.output)
    logger.info("Saved %d predictions to %s (%s)", len(task), args.output, SELECTED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="movie_mf", description="Collaborative filtering by matrix factorization.")
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = commands.add_parser("evaluate", help="cross-validate the selected model and baselines")
    evaluate_parser.add_argument("--folds", type=int, default=5)
    evaluate_parser.add_argument("--only", nargs="+", choices=list(MODELS), help="models to evaluate")
    evaluate_parser.set_defaults(handler=evaluate)

    tune_parser = commands.add_parser("tune", help="grid-search n_features, regularization, mean normalization")
    tune_parser.add_argument("--folds", type=int, default=5)
    tune_parser.add_argument("--output", type=Path, default=config.GRID_RESULTS_PATH)
    tune_parser.set_defaults(handler=tune)

    predict_parser = commands.add_parser("predict", help="fit on train.csv and fill in task.csv")
    predict_parser.add_argument("--output", type=Path, default=config.SUBMISSION_PATH)
    predict_parser.set_defaults(handler=predict)

    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
