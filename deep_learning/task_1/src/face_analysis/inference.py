import numpy as np
import torch
from PIL import Image

from face_analysis import config
from face_analysis.celeba import face_transform
from face_analysis.classifier import AttributeClassifier
from face_analysis.config import FaceBoxGeometry
from face_analysis.training import checkpoint_path


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_attribute_model(name: str, device: torch.device) -> AttributeClassifier:
    model = AttributeClassifier.load_from_checkpoint(checkpoint_path(name), map_location=device)
    return model.eval()


def crop_face(image: Image.Image, box: tuple[int, int, int, int], geometry: FaceBoxGeometry) -> Image.Image:
    x, y, w, h = box
    side = max(w, h) * geometry.scale
    center_x = x + w / 2
    center_y = y + h / 2 + geometry.shift * h
    left = round(center_x - side / 2)
    top = round(center_y - side / 2)
    return image.crop((left, top, left + round(side), top + round(side)))


class AttributePredictor:
    def __init__(self, name: str, device: torch.device):
        spec = config.ATTRIBUTE_MODELS[name]
        self.class_names = spec.class_names
        self.transform = face_transform(spec)
        self.device = device
        self.model = load_attribute_model(name, device)

    @torch.inference_mode()
    def predict(self, faces: list[Image.Image]) -> np.ndarray:
        batch = torch.stack([self.transform(face) for face in faces]).to(self.device)
        return torch.sigmoid(self.model(batch)).cpu().numpy()
