# Face attribute recognition and face detection

Two CNN classifiers recognise face attributes on CelebA: `Eyeglasses` with an architecture designed from scratch and
`Male` with a pretrained ResNet18 adapted by transfer learning and fine tuning. Both are tested on the CelebA test split,
on 100 hand-labelled WIDERFace images and live in the camera program. A Faster R-CNN face detector trained on WIDERFace
replaces the cascade detector in the camera program. Everything is written in PyTorch with torchvision,
PyTorch Lightning and TorchMetrics.

## Setup

```bash
make install
```

The datasets are loaded with `torchvision.datasets.CelebA` and `torchvision.datasets.WIDERFace` from `data/`.
`camera.py` and `face.xml` are the program and cascade provided with the task.

## Usage

```bash
make train              # train both attribute models on CelebA
make test-celeba        # test both models on the CelebA test split
make select-widerface   # choose 100 WIDERFace images with 3-5 good quality faces
make label-widerface    # label the chosen faces by hand (m/f, g/n, b = back, q = quit)
make test-widerface     # test both models on the labelled faces
make train-detector     # train the face detector on WIDERFace
make camera-cnn         # camera program with the trained CNN detector
make camera             # camera program with the original cascade detector
make test               # unit tests
make zip                # build source.zip
```

`PYTHONPATH=src .venv/bin/python -m face_analysis --help` lists all commands, including `calibrate-crop`.
Checkpoints, training logs (`metrics.csv`) and figures are written to `artifacts/`.

## Code layout

| File | Contents |
|---|---|
| `config.py` | paths and every hyperparameter |
| `celeba.py` | CelebA splits, the selected attribute as the label, transforms, class weight |
| `models.py` | the custom CNN, the adapted ResNet18, freezing of the backbone |
| `classifier.py` | `AttributeClassifier`, the Lightning module: weighted loss, training and validation steps, optimizer |
| `training.py` | early stopping, checkpointing, CSV logging, the two-stage transfer learning / fine tuning |
| `evaluation.py` | predictions, metrics, confusion matrix, examples of good and bad classifications |
| `widerface.py` | selection of the 100 test images, the labelling tool, face crops for testing |
| `inference.py` | loading trained models and cropping detected faces, shared by the tests and `camera.py` |
| `calibration.py` | measures how detector boxes map onto the CelebA training crop |
| `detector.py` | WIDERFace detection data, Faster R-CNN, its Lightning module and the detector used in `camera.py` |
| `plots.py` | loss curves, confusion matrices, example grids |

## Attribute classifiers

### Data

CelebA is used with its own `train` / `valid` / `test` split (162 770 / 19 867 / 19 962 aligned 178×218 images).
All training images are used. A model gets one of the 40 attributes as a binary label.

| Attribute | Positive share (train) | `pos_weight` |
|---|---|---|
| `Eyeglasses` | 6.5 % | 14.47 |
| `Male` | 41.9 % | 1.38 |

**Imbalance.** The loss is `BCEWithLogitsLoss(pos_weight = negatives / positives)`, computed on the training split.
An error on a rare positive example costs as much in total as the errors on all negatives. Without it a model that
always answers "no eyeglasses" would already reach 93.5 % accuracy.

**Face crop.** Every image is first cut to the central 148×148 square (`CELEBA_FACE_CROP`), which holds the face and
a little hair and background. Faces found by a detector are cut to the same framing (see *Face crops* below).

**Augmentation** (training only), chosen for the conditions of WIDERFace and the camera: horizontal flip, rotation up
to ±10°, Gaussian blur (p = 0.2), random resized crop of 75–100 % of the area, colour jitter (brightness, contrast,
saturation ±30 %, hue ±5 %) and grayscale (p = 0.1). Validation and test images are only cropped and resized.

### Custom CNN (`Eyeglasses`)

```
input 3×64×64
4 × [Conv3×3 → BN → ReLU → Conv3×3 → BN → ReLU → MaxPool 2×2]   channels 32, 64, 128, 256   → 256×4×4
global average pooling → Dropout(0.3) → Linear(256, 1)          → logit
```

1.17 M parameters. A VGG-style design: two 3×3 convolutions see a 5×5 field with fewer parameters than one 5×5
convolution, and each block doubles the channels while halving the resolution. Batch normalisation stabilises training,
global average pooling and dropout keep the classifier small and limit overfitting. Glasses are a local, high-contrast
pattern around the eyes, so 64×64 inputs are enough and keep an epoch under two minutes.
Input normalisation maps pixels to [−1, 1].

### ResNet18 (`Male`) — transfer learning and fine tuning

The torchvision ResNet18 pretrained on ImageNet (`IMAGENET1K_V1`) gets a new last layer `Linear(512, 1)` instead of the
1000-class `fc`. The data follow the pretraining assumptions: 224×224 input and the ImageNet mean and standard
deviation.

1. **Transfer learning:** every layer except `fc` is frozen (`requires_grad = False`) and the backbone is kept in
   evaluation mode, so its batch-norm statistics stay as in ImageNet. Only the new head is trained, `lr = 1e-3`.
2. **Fine tuning:** the best model of stage 1 is loaded, all 11.2 M parameters are unfrozen and the whole network is
   trained with a ten times smaller `lr = 1e-4`, so the pretrained features are adjusted, not overwritten.

### Training

AdamW (`weight_decay = 1e-4`), batch 128, at most 30 epochs per stage. The model is evaluated on the CelebA `valid`
split after every epoch. **Early stopping** ends a stage when the validation loss has not improved for 3 epochs, and
`ModelCheckpoint` keeps the weights from the epoch with the lowest validation loss. Those weights are used later.
The validation loss can be lower than the training loss because augmentation and dropout are active only during
training.

## Testing the attribute models

The decision threshold is 0.5 on the sigmoid output. `evaluate` writes the metrics, the confusion matrix and a grid of
correctly and incorrectly classified faces to `artifacts/figures/`.

### WIDERFace test set

`select-widerface` takes images from the WIDERFace **train** part with 3 to 5 annotated faces, where every face is at
least 40 px on its shorter side and has the best value of every quality flag in the annotations: `blur` clear,
`illumination` normal, `occlusion` none, `pose` typical, `invalid` false. 348 images qualify. 100 of them are drawn
with seed 42, 358 faces in total. They were labelled by hand with `label-widerface` into
`resources/widerface_test_faces.csv`. Labelling rules: sunglasses count as eyeglasses, as they do in CelebA, and
glasses pushed up onto the forehead also count as eyeglasses.

### Face crops

A detector box is a different region than the CelebA crop the models were trained on, and each detector draws its
boxes differently. `crop_face` therefore makes a square of side `scale · max(w, h)` around the box centre moved by
`shift · h`. `calibrate-crop` runs a detector on 300 CelebA training images and chooses `scale` and `shift` so that the
mean detected box is cut out exactly as the 148×148 training crop. The CNN detector learned to draw boxes like the
WIDERFace annotations, so its geometry is also used for the hand-labelled WIDERFace faces.

| Boxes | `scale` | `shift` |
|---|---|---|
| cascade (`face.xml`) | 2.23 | −0.34 |
| WIDERFace annotations and the CNN detector | 1.31 | −0.14 |

## Face detector

`fasterrcnn_mobilenet_v3_large_fpn` from torchvision with `weights=None`: the detector itself is trained from scratch
and only the MobileNetV3 backbone starts from ImageNet weights. `num_classes=2` (background and face). Images are
resized by the model so that the shorter side is 480 px and the longer at most 640 px.

**Data.** WIDERFace `train` is split 90 / 10 (seed 42) into training and validation images. WIDERFace `val` is not used
for training. Faces marked `invalid` or with zero size are dropped, and an image is kept only if it has 1 to 20 faces
and every face is at least 24 px. Crowds of tiny faces are not what the camera program sees, and such boxes would
mostly teach the model to fire on noise. 8202 images remain: 7382 for training and 820 for validation.

**Augmentation.** Horizontal flip (the boxes are flipped with the image by `torchvision.transforms.v2`) and colour
jitter.

**Training.** SGD with `lr = 0.005`, momentum 0.9, `weight_decay = 5e-4` (the values from the torchvision detection
tutorial), batch 8, at most 30 epochs.

**Early stopping on mAP.** The Faster R-CNN loss is a sum of four parts: the RPN classification and box losses and the
classification and box losses of the RoI head. When the RPN gets better, it passes more real faces to the head and the
head's task becomes harder, so the head's losses grow while the detector improves. The total loss therefore rises
during training and does not show which epoch is best. Early stopping and `ModelCheckpoint` use the **validation
mAP@0.5** (`torchmetrics.detection.MeanAveragePrecision`) instead, with patience 3. The losses are still computed on
the validation set and plotted. Training stopped after 10 epochs and the weights from epoch 7 were kept
(validation mAP@0.5 = 0.846), see `artifacts/figures/detector_curves.png`.

**In the camera program** a detection is accepted when its score is at least 0.7. `make camera-cnn` uses this
detector and `make camera` the original cascade, so both can be compared on the same scene.

## Results

| Model | Test set | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| `Eyeglasses`, custom CNN | CelebA test | 99.2 % | 0.900 | 0.990 | 0.943 |
| `Male`, ResNet18 | CelebA test | 98.5 % | 0.985 | 0.977 | 0.981 |
| `Eyeglasses`, custom CNN | WIDERFace (358 faces) | 97.5 % | 0.923 | 0.857 | 0.889 |
| `Male`, ResNet18 | WIDERFace (358 faces) | 90.8 % | 0.904 | 0.928 | 0.916 |
