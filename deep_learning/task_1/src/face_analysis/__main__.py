import argparse

import pandas as pd

from face_analysis import calibration, celeba, config, widerface
from face_analysis.detector import train_detector
from face_analysis.evaluation import evaluate
from face_analysis.training import train_attribute_model

MODEL_NAMES = list(config.ATTRIBUTE_MODELS)


def train(args: argparse.Namespace) -> None:
    train_attribute_model(args.model)


def test_celeba(args: argparse.Namespace) -> None:
    results = {}
    for name in args.models or MODEL_NAMES:
        spec = config.ATTRIBUTE_MODELS[name]
        dataset = celeba.load_split("test", spec, celeba.eval_transform(spec))
        results[name] = evaluate(name, dataset, "celeba")
    report(results, "celeba")


def select_widerface(args: argparse.Namespace) -> None:
    if config.WIDERFACE_TEST_FACES_PATH.exists() and not args.force:
        raise SystemExit(f"{config.WIDERFACE_TEST_FACES_PATH} already exists, use --force to overwrite the labels")
    table = widerface.select_test_faces()
    config.WIDERFACE_TEST_FACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.WIDERFACE_TEST_FACES_PATH, index=False)


def label_widerface(args: argparse.Namespace) -> None:
    widerface.label_test_faces()


def test_widerface(args: argparse.Namespace) -> None:
    table = widerface.load_test_faces()
    results = {}
    for name in args.models or MODEL_NAMES:
        spec = config.ATTRIBUTE_MODELS[name]
        dataset = widerface.WiderFaceCrops(table, name, celeba.face_transform(spec))
        results[name] = evaluate(name, dataset, "widerface")
    report(results, "widerface")


def detector(args: argparse.Namespace) -> None:
    train_detector()


def calibrate_crop(args: argparse.Namespace) -> None:
    geometry = calibration.calibrate(args.detector)
    print(f"FACE_BOX_GEOMETRY[{args.detector!r}] = {geometry}")


def report(results: dict[str, dict[str, float]], dataset_name: str) -> None:
    table = pd.DataFrame(results).T
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.ARTIFACTS_DIR / f"{dataset_name}_results.csv")
    print(table.round(4).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="face_analysis", description="Face attribute classification and detection.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train an attribute model on CelebA")
    train_parser.add_argument("model", choices=MODEL_NAMES)
    train_parser.set_defaults(handler=train)

    celeba_parser = commands.add_parser("test-celeba", help="test attribute models on the CelebA test split")
    celeba_parser.add_argument("models", nargs="*", choices=MODEL_NAMES)
    celeba_parser.set_defaults(handler=test_celeba)

    select_parser = commands.add_parser("select-widerface", help="select 100 WIDERFace images for testing")
    select_parser.add_argument("--force", action="store_true")
    select_parser.set_defaults(handler=select_widerface)

    label_parser = commands.add_parser("label-widerface", help="label the selected WIDERFace faces by hand")
    label_parser.set_defaults(handler=label_widerface)

    widerface_parser = commands.add_parser("test-widerface", help="test attribute models on the labelled faces")
    widerface_parser.add_argument("models", nargs="*", choices=MODEL_NAMES)
    widerface_parser.set_defaults(handler=test_widerface)

    detector_parser = commands.add_parser("train-detector", help="train the face detector on WIDERFace")
    detector_parser.set_defaults(handler=detector)

    calibrate_parser = commands.add_parser("calibrate-crop", help="measure how detector boxes map to CelebA crops")
    calibrate_parser.add_argument("detector", choices=["cascade", "cnn"])
    calibrate_parser.set_defaults(handler=calibrate_crop)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
