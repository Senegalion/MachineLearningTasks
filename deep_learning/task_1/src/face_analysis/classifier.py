import lightning as L
import torch
from torch import nn
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score

from face_analysis import config
from face_analysis.models import build_attribute_model, freeze_backbone


class AttributeClassifier(L.LightningModule):
    def __init__(self, architecture: str, learning_rate: float, pos_weight: float, frozen_backbone: bool = False):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_attribute_model(architecture)
        if frozen_backbone:
            freeze_backbone(self.model)
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        self.val_accuracy = BinaryAccuracy()
        self.val_f1 = BinaryF1Score()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images).squeeze(1)

    def on_train_epoch_start(self) -> None:
        if self.hparams.frozen_backbone:
            self.model.eval()

    def training_step(self, batch, batch_idx):
        images, labels = batch
        loss = self.loss_fn(self(images), labels)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        probabilities = torch.sigmoid(logits)
        self.val_accuracy(probabilities, labels.int())
        self.val_f1(probabilities, labels.int())
        self.log("val_loss", self.loss_fn(logits, labels), prog_bar=True)
        self.log("val_accuracy", self.val_accuracy)
        self.log("val_f1", self.val_f1)

    def configure_optimizers(self):
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return torch.optim.AdamW(parameters, lr=self.hparams.learning_rate, weight_decay=config.WEIGHT_DECAY)
