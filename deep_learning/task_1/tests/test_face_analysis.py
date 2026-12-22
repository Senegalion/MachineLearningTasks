import torch
from PIL import Image
from torchvision.io import write_jpeg

from face_analysis import config
from face_analysis.celeba import face_transform, positive_class_weight
from face_analysis.detector import WiderFaceDetection, eval_transform
from face_analysis.inference import crop_face
from face_analysis.models import FaceAttributeCNN, freeze_backbone, pretrained_resnet18
from face_analysis.widerface import is_test_candidate


def widerface_annotations(boxes, **overrides):
    n_faces = len(boxes)
    annotations = {name: torch.zeros(n_faces, dtype=torch.int64) for name in
                   ("blur", "expression", "illumination", "occlusion", "pose", "invalid")}
    annotations["bbox"] = torch.tensor(boxes)
    for name, values in overrides.items():
        annotations[name] = torch.tensor(values)
    return annotations


def test_custom_cnn_returns_one_logit_per_image():
    model = FaceAttributeCNN()
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 1)


def test_freeze_backbone_leaves_only_the_new_head_trainable():
    model = pretrained_resnet18()
    freeze_backbone(model)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {"fc.weight", "fc.bias"}


def test_face_transform_matches_model_input():
    spec = config.ATTRIBUTE_MODELS["male"]
    image = face_transform(spec)(Image.new("RGB", (100, 80)))
    assert image.shape == (3, spec.image_size, spec.image_size)


def test_positive_class_weight_is_ratio_of_negatives_to_positives():
    assert positive_class_weight(torch.tensor([1.0, 0.0, 0.0, 0.0])) == 3.0


def test_crop_face_is_a_square_scaled_around_the_box():
    geometry = config.FaceBoxGeometry(scale=2.0, shift=-0.25)
    image = Image.new("RGB", (400, 400))
    image.paste((255, 0, 0), (150, 80, 250, 180))
    crop = crop_face(image, (150, 130, 100, 100), geometry)
    assert crop.size == (200, 200)
    assert crop.getpixel((100, 100)) == (255, 0, 0)


def test_widerface_candidate_needs_three_to_five_good_faces():
    good = [[0, 0, 50, 60]] * 3
    assert is_test_candidate(widerface_annotations(good))
    assert not is_test_candidate(widerface_annotations(good[:2]))
    assert not is_test_candidate(widerface_annotations(good * 2))
    assert not is_test_candidate(widerface_annotations(good, blur=[0, 2, 0]))
    assert not is_test_candidate(widerface_annotations([[0, 0, 50, 60], [0, 0, 10, 12], [0, 0, 50, 60]]))


def test_detection_dataset_returns_boxes_and_face_labels(tmp_path):
    path = tmp_path / "image.jpg"
    write_jpeg(torch.zeros(3, 60, 80, dtype=torch.uint8), str(path))
    boxes = torch.tensor([[10.0, 5.0, 40.0, 50.0]])
    image, target = WiderFaceDetection([(str(path), boxes)], eval_transform())[0]
    assert image.dtype == torch.float32 and image.shape == (3, 60, 80)
    assert torch.equal(target["boxes"], boxes)
    assert target["labels"].tolist() == [1]
