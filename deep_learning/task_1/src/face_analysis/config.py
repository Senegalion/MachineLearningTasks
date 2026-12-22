from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
WIDERFACE_DIR = DATA_DIR / "widerface"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
LOGS_DIR = ARTIFACTS_DIR / "logs"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
WIDERFACE_TEST_FACES_PATH = PROJECT_ROOT / "resources" / "widerface_test_faces.csv"
CASCADE_PATH = PROJECT_ROOT / "face.xml"

SEED = 42
NUM_WORKERS = 8

BATCH_SIZE = 128
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 3
WEIGHT_DECAY = 1e-4
TRAIN_LIMIT = None
VALID_LIMIT = None

CELEBA_FACE_CROP = 148

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FaceBoxGeometry:
    scale: float
    shift: float


FACE_BOX_GEOMETRY = {
    "cascade": FaceBoxGeometry(scale=2.23, shift=-0.34),
    "cnn": FaceBoxGeometry(scale=1.31, shift=-0.14),
}


@dataclass(frozen=True)
class AttributeModelConfig:
    attribute: str
    class_names: tuple[str, str]
    architecture: str
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    learning_rate: float
    fine_tune_learning_rate: float | None = None


ATTRIBUTE_MODELS = {
    "eyeglasses": AttributeModelConfig(
        attribute="Eyeglasses",
        class_names=("No eyeglasses", "Eyeglasses"),
        architecture="custom_cnn",
        image_size=64,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        learning_rate=1e-3,
    ),
    "male": AttributeModelConfig(
        attribute="Male",
        class_names=("Female", "Male"),
        architecture="resnet18",
        image_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        learning_rate=1e-3,
        fine_tune_learning_rate=1e-4,
    ),
}

WIDERFACE_TEST_IMAGES = 100
WIDERFACE_TEST_MIN_FACES = 3
WIDERFACE_TEST_MAX_FACES = 5
WIDERFACE_TEST_MIN_FACE_SIZE = 40

DETECTOR_BATCH_SIZE = 8
DETECTOR_LEARNING_RATE = 0.005
DETECTOR_MOMENTUM = 0.9
DETECTOR_WEIGHT_DECAY = 5e-4
DETECTOR_MIN_FACE_SIZE = 24
DETECTOR_MAX_FACES = 20
DETECTOR_VALID_FRACTION = 0.1
DETECTOR_IMAGE_MIN_SIZE = 480
DETECTOR_IMAGE_MAX_SIZE = 640
DETECTOR_SCORE_THRESHOLD = 0.7
