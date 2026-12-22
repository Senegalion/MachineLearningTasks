import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision.transforms import v2

from face_analysis import config
from face_analysis.config import AttributeModelConfig


class SelectAttribute:
    def __init__(self, index: int):
        self.index = index

    def __call__(self, attributes: torch.Tensor) -> torch.Tensor:
        return attributes[self.index].float()


def face_transform(spec: AttributeModelConfig) -> v2.Compose:
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((spec.image_size, spec.image_size)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(spec.mean, spec.std),
    ])


def eval_transform(spec: AttributeModelConfig) -> v2.Compose:
    return v2.Compose([v2.CenterCrop(config.CELEBA_FACE_CROP), face_transform(spec)])


def train_transform(spec: AttributeModelConfig) -> v2.Compose:
    return v2.Compose([
        v2.ToImage(),
        v2.CenterCrop(config.CELEBA_FACE_CROP),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(10),
        v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.2),
        v2.RandomResizedCrop(spec.image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        v2.RandomGrayscale(p=0.1),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(spec.mean, spec.std),
    ])


def load_split(split: str, spec: AttributeModelConfig, transform: v2.Compose, limit: int | None = None) -> Dataset:
    dataset = datasets.CelebA(config.DATA_DIR, split=split, target_type="attr", transform=transform)
    dataset.target_transform = SelectAttribute(dataset.attr_names.index(spec.attribute))
    if limit is None or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(config.SEED)
    indices = torch.randperm(len(dataset), generator=generator)[:limit]
    return Subset(dataset, indices.tolist())


def attribute_labels(dataset: Dataset) -> torch.Tensor:
    if isinstance(dataset, Subset):
        return attribute_labels(dataset.dataset)[dataset.indices]
    return dataset.attr[:, dataset.target_transform.index].float()


def positive_class_weight(labels: torch.Tensor) -> float:
    positives = labels.sum().item()
    return (len(labels) - positives) / positives


def make_loader(dataset: Dataset, shuffle: bool, batch_size: int = config.BATCH_SIZE) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        persistent_workers=True,
    )
