import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import v2

from face_analysis import config
from face_analysis.inference import crop_face

TRAIN_IMAGES_DIR = config.WIDERFACE_DIR / "WIDER_train" / "images"
QUALITY_ATTRIBUTES = ("blur", "illumination", "occlusion", "pose", "invalid")
LABEL_KEYS = {
    "male": {ord("m"): 1, ord("f"): 0},
    "eyeglasses": {ord("g"): 1, ord("n"): 0},
}
PROMPTS = {
    "male": "m = male, f = female",
    "eyeglasses": "g = glasses, n = no glasses",
}


def is_good_face(annotations: dict[str, torch.Tensor], index: int) -> bool:
    _, _, width, height = annotations["bbox"][index].tolist()
    large_enough = min(width, height) >= config.WIDERFACE_TEST_MIN_FACE_SIZE
    return large_enough and all(annotations[name][index].item() == 0 for name in QUALITY_ATTRIBUTES)


def is_test_candidate(annotations: dict[str, torch.Tensor]) -> bool:
    n_faces = len(annotations["bbox"])
    if not config.WIDERFACE_TEST_MIN_FACES <= n_faces <= config.WIDERFACE_TEST_MAX_FACES:
        return False
    return all(is_good_face(annotations, index) for index in range(n_faces))


def select_test_faces() -> pd.DataFrame:
    dataset = datasets.WIDERFace(config.DATA_DIR, split="train")
    candidates = [info for info in dataset.img_info if is_test_candidate(info["annotations"])]
    chosen = random.Random(config.SEED).sample(candidates, config.WIDERFACE_TEST_IMAGES)
    rows = []
    for info in sorted(chosen, key=lambda info: info["img_path"]):
        image = str(Path(info["img_path"]).relative_to(TRAIN_IMAGES_DIR))
        for face, (x, y, w, h) in enumerate(info["annotations"]["bbox"].tolist()):
            rows.append({"image": image, "face": face, "x": x, "y": y, "w": w, "h": h})
    table = pd.DataFrame(rows).assign(male=pd.NA, eyeglasses=pd.NA)
    print(f"{len(candidates)} candidate images, selected {len(chosen)} with {len(table)} faces")
    return table


def load_test_faces() -> pd.DataFrame:
    table = pd.read_csv(config.WIDERFACE_TEST_FACES_PATH)
    missing = table[list(LABEL_KEYS)].isna().any(axis=1).sum()
    if missing:
        raise RuntimeError(f"{missing} faces are not labelled yet, run label-widerface first")
    return table


class WiderFaceCrops(Dataset):
    def __init__(self, table: pd.DataFrame, column: str, transform: v2.Compose):
        self.table = table.reset_index(drop=True)
        self.column = column
        self.transform = transform

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int):
        row = self.table.iloc[index]
        image = Image.open(TRAIN_IMAGES_DIR / row["image"]).convert("RGB")
        face = crop_face(image, (row["x"], row["y"], row["w"], row["h"]), config.FACE_BOX_GEOMETRY["cnn"])
        return self.transform(face), float(row[self.column])


def labelling_view(row: pd.Series, column: str, progress: str) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(TRAIN_IMAGES_DIR / row["image"]))
    x, y, w, h = int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"])
    face = image[max(y - h // 2, 0):y + h + h // 2, max(x - w // 2, 0):x + w + w // 2]
    face = cv2.resize(face, (320, round(320 * face.shape[0] / face.shape[1])))
    panel = cv2.copyMakeBorder(face, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(panel, progress, (8, face.shape[0] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(panel, PROMPTS[column], (8, face.shape[0] + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    scale = min(1.0, 900 / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale), panel


def label_test_faces() -> None:
    table = pd.read_csv(config.WIDERFACE_TEST_FACES_PATH)
    columns = list(LABEL_KEYS)
    steps = [(row, column) for row in table.index for column in columns]
    position = next((i for i, (row, column) in enumerate(steps) if pd.isna(table.loc[row, column])), len(steps))
    while position < len(steps):
        row, column = steps[position]
        progress = f"face {row + 1}/{len(table)}   b = back, q = quit"
        image, panel = labelling_view(table.loc[row], column, progress)
        cv2.imshow("image", image)
        cv2.imshow("face", panel)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            position = max(position - 1, 0)
        elif key in LABEL_KEYS[column]:
            table.loc[row, column] = LABEL_KEYS[column][key]
            table[columns] = table[columns].astype("Int64")
            table.to_csv(config.WIDERFACE_TEST_FACES_PATH, index=False)
            position += 1
    cv2.destroyAllWindows()
    print(f"Labelled {position}/{len(steps)} answers in {config.WIDERFACE_TEST_FACES_PATH}")
