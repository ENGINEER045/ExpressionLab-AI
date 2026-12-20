"""Local supervised expression classification with OpenCV."""
from pathlib import Path
import hashlib
import cv2 as cv
import numpy as np

LABELS = ("Happy", "Sad", "Funny", "Neutral", "Angry", "Surprised")
MINIMUM = 10
detector = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")
hog = cv.HOGDescriptor((80, 80), (20, 20), (10, 10), (10, 10), 9)


def crop(raw):
    if not raw:
        raise ValueError("Choose a photo first.")
    image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Cannot read this photo. Try a JPG or PNG.")
    if max(image.shape) > 900:
        scale = 900 / max(image.shape)
        image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    boxes = detector.detectMultiScale(cv.equalizeHist(image), 1.1, 5, minSize=(65, 65))
    if len(boxes) != 1:
        raise ValueError("Show just one face." if len(boxes) else "Face the camera and move closer in good light.")
    x, y, w, h = boxes[0]
    return cv.resize(image[y:y+h, x:x+w], (80, 80), interpolation=cv.INTER_AREA)


def features(face):
    # Contrast normalization and local edge directions capture changes around eyes and mouth.
    gray = cv.createCLAHE(2.0, (5, 5)).apply(face)
    return hog.compute(gray).ravel()


class Studio:
    def __init__(self, folder):
        self.folder = Path(folder)
        for name in LABELS:
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "classifier.xml"
        self.model = cv.ml.SVM_load(str(self.path)) if self.path.exists() else None

    def samples(self):
        return {name: sorted((self.folder / name).glob("*.png")) for name in LABELS}

    def add(self, name, face):
        if name not in LABELS:
            raise ValueError("Select an expression.")
        key = hashlib.sha256(face.tobytes()).hexdigest() + ".png"
        if any((self.folder / label / key).exists() for label in LABELS):
            raise ValueError("This face crop is already saved.")
        (self.folder / name / key).write_bytes(cv.imencode(".png", face)[1].tobytes())

    def train(self):
        groups = {k: v for k, v in self.samples().items() if v}
        if len(groups) < 2 or min(map(len, groups.values())) < MINIMUM:
            raise ValueError("Use at least two expressions with 10 or more photos in each nonempty category.")
        x, y = [], []
        for name, files in groups.items():
            for path in files:
                face = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_GRAYSCALE)
                if face is None or face.shape != (80, 80):
                    raise ValueError("Invalid crop. Remove " + str(path))
                for view in (face, cv.flip(face, 1)):
                    x.append(features(view))
                    y.append(LABELS.index(name))
        model = cv.ml.SVM_create()
        model.setType(cv.ml.SVM_C_SVC)
        model.setKernel(cv.ml.SVM_LINEAR)
        model.setC(1.0)
        model.train(np.array(x, np.float32), cv.ml.ROW_SAMPLE, np.array(y, np.int32))
        temp = self.folder / "training.xml"
        model.save(str(temp))
        temp.replace(self.path)
        self.model = model

    def predict(self, face):
        if self.model is None:
            raise ValueError("Train a model first.")
        _, result = self.model.predict(features(face)[None, :])
        return LABELS[int(result[0, 0])]
