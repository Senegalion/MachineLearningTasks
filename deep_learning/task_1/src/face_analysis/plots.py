from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch


def epoch_metrics(path: Path, columns: list[str]) -> pd.DataFrame:
    metrics = pd.read_csv(path)
    return metrics.groupby("epoch")[columns].mean().reset_index(drop=True)


def loss_curves(paths: list[Path], stage_names: list[str], output: Path) -> None:
    losses = [epoch_metrics(path, ["train_loss", "val_loss"]) for path in paths]
    history = pd.concat(losses, ignore_index=True)
    epochs = history.index + 1

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train_loss"], "o-", label="train")
    ax.plot(epochs, history["val_loss"], "o-", label="validation")
    best = history["val_loss"].idxmin()
    ax.plot(epochs[best], history["val_loss"][best], "k*", markersize=14, label="selected model")
    if len(losses) > 1:
        start = 0
        for stage_losses, stage_name in zip(losses, stage_names):
            if start > 0:
                ax.axvline(start + 0.5, color="gray", linestyle="--")
            ax.text(start + 0.7, ax.get_ylim()[1], stage_name, va="top", color="gray")
            start += len(stage_losses)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)
    save(fig, output)


def detector_curves(path: Path, output: Path) -> None:
    history = epoch_metrics(path, ["train_loss", "val_loss", "val_map_50"])
    epochs = history.index + 1
    best = history["val_map_50"].idxmax()

    fig, (loss_ax, map_ax) = plt.subplots(1, 2, figsize=(10, 4))
    loss_ax.plot(epochs, history["train_loss"], "o-", label="train")
    loss_ax.plot(epochs, history["val_loss"], "o-", label="validation")
    loss_ax.axvline(epochs[best], color="black", linestyle="--", label="selected model")
    loss_ax.set_xlabel("epoch")
    loss_ax.set_ylabel("loss")
    loss_ax.legend()
    loss_ax.grid(alpha=0.3)

    map_ax.plot(epochs, history["val_map_50"], "o-", color="tab:green", label="validation")
    map_ax.plot(epochs[best], history["val_map_50"][best], "k*", markersize=14, label="selected model")
    map_ax.set_xlabel("epoch")
    map_ax.set_ylabel("mAP@0.5")
    map_ax.legend()
    map_ax.grid(alpha=0.3)
    save(fig, output)


def confusion_matrix(matrix: torch.Tensor, class_names: tuple[str, str], title: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            value = int(matrix[row, column])
            color = "white" if value > matrix.max() / 2 else "black"
            ax.text(column, row, str(value), ha="center", va="center", color=color, fontsize=13)
    ax.set_xticks([0, 1], class_names)
    ax.set_yticks([0, 1], class_names, rotation=90, va="center")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    save(fig, output)


def example_grid(rows: dict[str, list[tuple[torch.Tensor, str]]], output: Path) -> None:
    n_columns = max(len(examples) for examples in rows.values())
    fig, axes = plt.subplots(len(rows), n_columns, figsize=(1.6 * n_columns, 2.4 * len(rows)), squeeze=False)
    for row_axes, (row_name, examples) in zip(axes, rows.items()):
        for ax in row_axes:
            ax.axis("off")
        for ax, (image, caption) in zip(row_axes, examples):
            ax.imshow(image.permute(1, 2, 0).clamp(0, 1))
            ax.set_title(caption, fontsize=7)
        row_axes[0].text(-0.15, 0.5, row_name, transform=row_axes[0].transAxes, rotation=90,
                         ha="right", va="center", fontsize=10, fontweight="bold")
    save(fig, output)


def save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
