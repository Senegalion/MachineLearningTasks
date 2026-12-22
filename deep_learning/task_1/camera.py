import argparse

import cv2
from PIL import Image
from skimage.feature import Cascade

from face_analysis import config
from face_analysis.detector import CnnFaceDetector
from face_analysis.inference import AttributePredictor, crop_face, default_device

ATTRIBUTE_MODELS = ("male", "eyeglasses")


def detect(frame, detector):
    detections = detector.detect_multi_scale(img=frame, scale_factor=1.2, step_ratio=1,
                                             min_size=(100, 100), max_size=(200, 200))
    boxes = []
    for detection in detections:
        x = detection['c']
        y = detection['r']
        w = detection['width']
        h = detection['height']
        boxes.append((x, y, w, h))
    return boxes


def describe(frame, boxes, predictors, geometry):
    if not boxes:
        return []
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    faces = [crop_face(image, box, geometry) for box in boxes]
    labels = [[] for _ in boxes]
    for predictor in predictors:
        for face_labels, probability in zip(labels, predictor.predict(faces)):
            present = probability >= 0.5
            confidence = probability if present else 1 - probability
            face_labels.append(f"{predictor.class_names[int(present)]} {confidence:.2f}")
    return labels


def draw(frame, boxes, labels):
    for (x, y, w, h), lines in zip(boxes, labels):
        frame = cv2.rectangle(frame, (x, y), (x + w, y + h), color=(255, 0, 0), thickness=2)
        for row, line in enumerate(reversed(lines)):
            cv2.putText(frame, line, (x, y - 8 - 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


def parse_args():
    parser = argparse.ArgumentParser(description="Face detection and attribute recognition on a camera image.")
    parser.add_argument("--detector", choices=["cascade", "cnn"], default="cnn")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    device = default_device()
    if args.detector == "cascade":
        cascade = Cascade("./face.xml")

        def find_faces(frame):
            return detect(frame, cascade)
    else:
        cnn_detector = CnnFaceDetector(device)

        def find_faces(frame):
            return cnn_detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    geometry = config.FACE_BOX_GEOMETRY[args.detector]
    predictors = [AttributePredictor(name, device) for name in ATTRIBUTE_MODELS]

    cap = cv2.VideoCapture(0)
    skip = 5
    i = 0
    boxes = []
    labels = []
    while (True):
        ret, frame = cap.read()
        if i % skip == 0:
            boxes = find_faces(frame)
            labels = describe(frame, boxes, predictors, geometry)
        draw(frame, boxes, labels)
        cv2.imshow('Test', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        i += 1
    cap.release()
    cv2.destroyAllWindows()
