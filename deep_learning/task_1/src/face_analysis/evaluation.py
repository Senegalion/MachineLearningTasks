import torch
from torch.utils.data import DataLoader, Dataset
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_confusion_matrix,
    binary_f1_score,
    binary_precision,
    binary_recall,
    binary_specificity,
)

from face_analysis import celeba, config, plots
from face_analysis.config import AttributeModelConfig
from face_analysis.inference import default_device, load_attribute_model

EXAMPLES_PER_GROUP = 4


@torch.inference_mode()
def predict(model: torch.nn.Module, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities, labels = [], []
    for images, batch_labels in loader:
        probabilities.append(torch.sigmoid(model(images.to(model.device))).cpu())
        labels.append(batch_labels)
    return torch.cat(probabilities), torch.cat(labels).int()


def summarize(predictions: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    return {
        "accuracy": binary_accuracy(predictions, labels).item(),
        "precision": binary_precision(predictions, labels).item(),
        "recall": binary_recall(predictions, labels).item(),
        "specificity": binary_specificity(predictions, labels).item(),
        "f1": binary_f1_score(predictions, labels).item(),
    }


def denormalize(image: torch.Tensor, spec: AttributeModelConfig) -> torch.Tensor:
    mean = torch.tensor(spec.mean).view(3, 1, 1)
    std = torch.tensor(spec.std).view(3, 1, 1)
    return image * std + mean


def pick(mask: torch.Tensor, generator: torch.Generator) -> list[int]:
    indices = torch.nonzero(mask).flatten()
    return indices[torch.randperm(len(indices), generator=generator)[:EXAMPLES_PER_GROUP]].tolist()


def examples(dataset: Dataset, probabilities: torch.Tensor, predictions: torch.Tensor, labels: torch.Tensor,
             spec: AttributeModelConfig) -> dict[str, list[tuple[torch.Tensor, str]]]:
    generator = torch.Generator().manual_seed(config.SEED)
    correct = predictions == labels
    groups = {
        "Correctly classified": pick(correct & (labels == 1), generator) + pick(correct & (labels == 0), generator),
        "Misclassified": pick(~correct & (labels == 1), generator) + pick(~correct & (labels == 0), generator),
    }
    rows = {}
    for row_name, indices in groups.items():
        rows[row_name] = [
            (
                denormalize(dataset[index][0], spec),
                f"true: {spec.class_names[labels[index]]}\n"
                f"pred: {spec.class_names[predictions[index]]}\np = {probabilities[index]:.2f}",
            )
            for index in indices
        ]
    return rows


def evaluate(name: str, dataset: Dataset, dataset_name: str) -> dict[str, float]:
    spec = config.ATTRIBUTE_MODELS[name]
    model = load_attribute_model(name, default_device())
    probabilities, labels = predict(model, celeba.make_loader(dataset, shuffle=False))
    predictions = (probabilities >= 0.5).int()

    matrix = binary_confusion_matrix(predictions, labels)
    title = f"{spec.attribute} ({dataset_name})"
    plots.confusion_matrix(matrix, spec.class_names, title, config.FIGURES_DIR / f"{dataset_name}_{name}_confusion.png")
    rows = examples(dataset, probabilities, predictions, labels, spec)
    plots.example_grid(rows, config.FIGURES_DIR / f"{dataset_name}_{name}_examples.png")
    return {"faces": len(labels), "positives": int(labels.sum())} | summarize(predictions, labels)
