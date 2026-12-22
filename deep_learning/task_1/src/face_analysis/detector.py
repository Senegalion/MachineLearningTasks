import random

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection import MeanAveragePrecision
from torchvision import datasets, tv_tensors
from torchvision.io import ImageReadMode, decode_image
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.ops import box_convert
from torchvision.transforms import v2

from face_analysis import config, plots
from face_analysis.training import checkpoint_path, fit, metrics_path


def build_detector() -> torch.nn.Module:
    return fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
        num_classes=2,
        min_size=config.DETECTOR_IMAGE_MIN_SIZE,
        max_size=config.DETECTOR_IMAGE_MAX_SIZE,
    )


def detection_samples(split: str) -> list[tuple[str, torch.Tensor]]:
    dataset = datasets.WIDERFace(config.DATA_DIR, split=split)
    samples = []
    for info in dataset.img_info:
        annotations = info["annotations"]
        boxes = annotations["bbox"]
        valid = (annotations["invalid"] == 0) & (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        boxes = boxes[valid].float()
        if 1 <= len(boxes) <= config.DETECTOR_MAX_FACES and boxes[:, 2:].min() >= config.DETECTOR_MIN_FACE_SIZE:
            samples.append((info["img_path"], box_convert(boxes, in_fmt="xywh", out_fmt="xyxy")))
    return samples


def train_transform() -> v2.Compose:
    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        v2.ToDtype(torch.float32, scale=True),
    ])


def eval_transform() -> v2.Compose:
    return v2.Compose([v2.ToDtype(torch.float32, scale=True)])


class WiderFaceDetection(Dataset):
    def __init__(self, samples: list[tuple[str, torch.Tensor]], transform: v2.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, boxes = self.samples[index]
        image = tv_tensors.Image(decode_image(path, mode=ImageReadMode.RGB))
        target = {
            "boxes": tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=image.shape[-2:]),
            "labels": torch.ones(len(boxes), dtype=torch.int64),
        }
        return self.transform(image, target)


def collate(batch):
    return tuple(zip(*batch))


def make_loader(dataset: Dataset, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.DETECTOR_BATCH_SIZE,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        persistent_workers=True,
        collate_fn=collate,
    )


class FaceDetector(L.LightningModule):
    def __init__(self, learning_rate: float = config.DETECTOR_LEARNING_RATE):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_detector()
        self.val_map = MeanAveragePrecision(iou_type="bbox")

    def forward(self, images: list[torch.Tensor]):
        return self.model(images)

    def step(self, batch, stage: str) -> torch.Tensor:
        images, targets = batch
        losses = self.model(list(images), list(targets))
        loss = sum(losses.values())
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(images))
        components = {f"{stage}_{name}": value for name, value in losses.items()}
        self.log_dict(components, on_step=False, on_epoch=True, batch_size=len(images))
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        images, targets = batch
        self.model.train()
        self.step(batch, "val")
        self.model.eval()
        self.val_map.update(self.model(list(images)), list(targets))

    def on_validation_epoch_end(self) -> None:
        self.log("val_map_50", self.val_map.compute()["map_50"], prog_bar=True)
        self.val_map.reset()

    def configure_optimizers(self):
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return torch.optim.SGD(
            parameters,
            lr=self.hparams.learning_rate,
            momentum=config.DETECTOR_MOMENTUM,
            weight_decay=config.DETECTOR_WEIGHT_DECAY,
        )


def train_detector() -> None:
    L.seed_everything(config.SEED)
    samples = detection_samples("train")
    random.Random(config.SEED).shuffle(samples)
    n_valid = round(len(samples) * config.DETECTOR_VALID_FRACTION)
    train_set = WiderFaceDetection(samples[n_valid:], train_transform())
    valid_set = WiderFaceDetection(samples[:n_valid], eval_transform())
    print(f"Detector data: {len(train_set)} training and {len(valid_set)} validation images")
    train_loader = make_loader(train_set, shuffle=True)
    valid_loader = make_loader(valid_set, shuffle=False)
    fit(FaceDetector(), train_loader, valid_loader, "detector", monitor="val_map_50", mode="max")
    plots.detector_curves(metrics_path("detector"), config.FIGURES_DIR / "detector_curves.png")


class CnnFaceDetector:
    def __init__(self, device: torch.device, score_threshold: float = config.DETECTOR_SCORE_THRESHOLD):
        self.device = device
        self.score_threshold = score_threshold
        self.model = FaceDetector.load_from_checkpoint(checkpoint_path("detector"), map_location=device).model.eval()

    @torch.inference_mode()
    def detect(self, rgb_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        image = torch.from_numpy(rgb_image).permute(2, 0, 1).float().div(255).to(self.device)
        output = self.model([image])[0]
        boxes = output["boxes"][output["scores"] >= self.score_threshold].round().int().cpu().tolist()
        return [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]
