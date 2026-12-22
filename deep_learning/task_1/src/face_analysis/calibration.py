from collections.abc import Callable

import numpy as np
from skimage.feature import Cascade
from torchvision import datasets

from face_analysis import config
from face_analysis.config import FaceBoxGeometry
from face_analysis.detector import CnnFaceDetector
from face_analysis.inference import default_device

CALIBRATION_IMAGES = 300

Box = tuple[int, int, int, int]


def cascade_boxes() -> Callable[[np.ndarray], list[Box]]:
    cascade = Cascade(str(config.CASCADE_PATH))

    def detect(image: np.ndarray) -> list[Box]:
        detections = cascade.detect_multi_scale(img=image, scale_factor=1.2, step_ratio=1,
                                                min_size=(40, 40), max_size=(178, 178))
        return [(d["c"], d["r"], d["width"], d["height"]) for d in detections]

    return detect


def cnn_boxes() -> Callable[[np.ndarray], list[Box]]:
    return CnnFaceDetector(default_device()).detect


def measure_geometry(detect: Callable[[np.ndarray], list[Box]], images: list[np.ndarray]) -> FaceBoxGeometry:
    boxes = np.array([boxes[0] for boxes in map(detect, images) if len(boxes) == 1], dtype=float)
    x, y, w, h = boxes.T
    image_center_y = images[0].shape[0] / 2
    scale = config.CELEBA_FACE_CROP / np.maximum(w, h).mean()
    shift = ((image_center_y - (y + h / 2)) / h).mean()
    print(f"{len(boxes)}/{len(images)} images with exactly one face, mean box w={w.mean():.1f} h={h.mean():.1f}")
    return FaceBoxGeometry(scale=round(float(scale), 2), shift=round(float(shift), 2))


def calibrate(detector: str) -> FaceBoxGeometry:
    dataset = datasets.CelebA(config.DATA_DIR, split="train", target_type="attr")
    images = [np.array(dataset[index][0]) for index in range(CALIBRATION_IMAGES)]
    detect = cascade_boxes() if detector == "cascade" else cnn_boxes()
    return measure_geometry(detect, images)
