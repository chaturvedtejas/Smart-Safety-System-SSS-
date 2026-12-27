"""Finds faces, checks each one for a mask and recognises registered people."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

MODELS = Path(__file__).parent / "models"
LABELS = ["No Mask", "Improper Mask", "Proper Mask"]
COLORS = {"No Mask": (0, 0, 255), "Improper Mask": (0, 165, 255), "Proper Mask": (0, 170, 0), "Unsure": (128, 128, 128)}
CROP_SIZE = 128
SAME_PERSON = 0.363  # cosine similarity recommended for the SFace model


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    label: str
    confidence: float
    person: str = "Unknown"


def crop_face(image, box):
    """Cut out a face with a 10% border. Training and live use must do exactly the same."""
    x1, y1, x2, y2 = box
    border = int(0.1 * max(x2 - x1, y2 - y1))
    crop = image[max(0, y1 - border):y2 + border, max(0, x1 - border):x2 + border]
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE))


class MaskClassifier:
    def __init__(self, path=MODELS / "mask.tflite"):
        self.model = Interpreter(model_path=str(path))
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]["index"]
        self.output = self.model.get_output_details()[0]["index"]

    def predict(self, crop_bgr):
        """Return the chance of each label. The model scales pixels itself, so it gets plain 0-255 values."""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype("float32")
        self.model.set_tensor(self.input, rgb[None])
        self.model.invoke()
        return self.model.get_tensor(self.output)[0]


class PeopleBook:
    """Registered faces. Only number vectors are stored, not photos."""

    def __init__(self, path, model=MODELS / "sface.onnx"):
        self.path = Path(path)
        self.model = cv2.FaceRecognizerSF.create(str(model), "") if Path(model).exists() else None
        self.names, self.vectors = [], np.empty((0, 128), "float32")
        if self.path.exists():
            with np.load(self.path) as saved:
                self.names, self.vectors = saved["names"].tolist(), saved["vectors"]

    def _vector(self, image, row):
        vector = self.model.feature(self.model.alignCrop(image, row)).flatten()
        return vector / np.linalg.norm(vector)

    def add(self, name, image, row):
        self.names.append(name)
        self.vectors = np.vstack([self.vectors, self._vector(image, row)])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, names=np.array(self.names), vectors=self.vectors)

    def find(self, image, row):
        if self.model is None or not self.names:
            return "Unknown"
        scores = self.vectors @ self._vector(image, row)
        best = int(scores.argmax())
        return self.names[best] if scores[best] >= SAME_PERSON else "Unknown"


class Vision:
    def __init__(self, faces_path, min_confidence=0.6):
        self.detector = cv2.FaceDetectorYN.create(str(MODELS / "yunet.onnx"), "", (320, 320), 0.5)
        self.classifier = MaskClassifier()
        self.people = PeopleBook(faces_path)
        self.min_confidence = min_confidence

    def _find_faces(self, image):
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        rows = self.detector.detect(image)[1]
        return [] if rows is None else rows

    def analyse(self, image):
        height, width = image.shape[:2]
        faces = []
        for row in self._find_faces(image):
            x, y, w, h = row[:4].astype(int)
            box = (max(0, x), max(0, y), min(width, x + w), min(height, y + h))
            if box[2] - box[0] < 20 or box[3] - box[1] < 20:
                continue  # too small to judge
            chances = self.classifier.predict(crop_face(image, box))
            best = int(chances.argmax())
            label = LABELS[best] if chances[best] >= self.min_confidence else "Unsure"
            faces.append(Face(tuple(map(int, box)), label, float(chances[best]), self.people.find(image, row)))
        return faces

    def register(self, name, image):
        """Learn a person from a photo. Returns an error message, or None when it worked."""
        if self.people.model is None:
            return "The face recognition model is missing. Run: python get_face_model.py"
        rows = self._find_faces(image)
        if len(rows) != 1:
            return f"The photo must show exactly one face, but {len(rows)} were found."
        self.people.add(name, image, rows[0])
        return None


def draw(image, faces):
    for face in faces:
        x1, y1, x2, y2 = face.box
        color = COLORS[face.label]
        text = f"{face.label} {face.confidence:.0%}" + ("" if face.person == "Unknown" else f" | {face.person}")
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1, height + 8)
        cv2.rectangle(image, (x1, top - height - 8), (x1 + width + 6, top), color, -1)
        cv2.putText(image, text, (x1 + 3, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def overlap(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


class EventFilter:
    """Turns results of every frame into single events, so one visitor is not counted 30 times a second.

    A face is reported when its label has stayed the same for 3 frames, and again when the label
    changes or `every` seconds have passed.
    """

    def __init__(self, every=10.0):
        self.every = every
        self.seen = []  # one dict per face in view

    def new_events(self, faces, now):
        events, still_here = [], []
        for face in faces:
            old = max(self.seen, key=lambda s: overlap(s["box"], face.box), default=None)
            if old is None or overlap(old["box"], face.box) < 0.3:
                old = {"label": None, "count": 0, "logged": None, "logged_at": 0}
            else:
                self.seen.remove(old)
            old["count"] = old["count"] + 1 if old["label"] == face.label else 1
            old.update(label=face.label, box=face.box, seen_at=now)
            changed = old["logged"] != face.label or now - old["logged_at"] >= self.every
            if face.label != "Unsure" and old["count"] >= 3 and changed:
                old.update(logged=face.label, logged_at=now)
                events.append(face)
            still_here.append(old)
        # Remember faces for a second, because the detector can miss a frame.
        self.seen = still_here + [s for s in self.seen if now - s["seen_at"] < 1]
        return events
