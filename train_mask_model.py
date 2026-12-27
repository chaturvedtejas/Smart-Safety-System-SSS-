"""Train the mask model and test it on photos it has never seen.

Data: the "Face Mask Detection" dataset (853 photos with face boxes), as on Kaggle (andrewmvd/face-mask-detection)
and Hugging Face (hmnshudhmn24/face-mask-detection). The folder needs `images/` and `annotations/`.

    pip install -r requirements-train.txt
    python train_mask_model.py path/to/dataset
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

from vision import CROP_SIZE, LABELS, MODELS, MaskClassifier, crop_face

NAMES = {"without_mask": 0, "mask_weared_incorrect": 1, "with_mask": 2}
MIN_FACE = 20  # pixels, the same limit as in live use


def load(folder):
    """Return face crops, labels, and the photo each face came from."""
    crops, labels, photos = [], [], []
    for number, path in enumerate(sorted((folder / "annotations").glob("*.xml"))):
        image = cv2.imread(str(folder / "images" / f"{path.stem}.png"))
        for item in ET.parse(path).findall("object"):
            box = [int(item.find(f"bndbox/{side}").text) for side in ("xmin", "ymin", "xmax", "ymax")]
            if min(box[2] - box[0], box[3] - box[1]) >= MIN_FACE:
                crops.append(cv2.cvtColor(crop_face(image, box), cv2.COLOR_BGR2RGB))
                labels.append(NAMES[item.find("name").text])
                photos.append(number)
    return np.array(crops, "float32"), np.array(labels), np.array(photos)


def split(x, y, photos, seed):
    """Split by photo. Faces from one photo look alike, so they must stay on the same side."""
    return next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(x, y, photos))


def build():
    layers = tf.keras.layers
    base = tf.keras.applications.MobileNetV3Small(
        input_shape=(CROP_SIZE, CROP_SIZE, 3), include_top=False, pooling="avg", weights="imagenet")
    inputs = tf.keras.Input((CROP_SIZE, CROP_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomBrightness(0.15)(x)
    x = base(x, training=False)  # MobileNetV3 scales the pixels itself: do not divide by 255
    x = layers.Dropout(0.3)(x)
    return tf.keras.Model(inputs, layers.Dense(len(LABELS), activation="softmax")(x)), base


class KeepBest(tf.keras.callbacks.Callback):
    """Remember the weights with the best macro F1, which counts all three classes equally."""

    def __init__(self, x, y):
        super().__init__()
        self.x, self.y, self.best, self.weights = x, y, 0, None

    def on_epoch_end(self, epoch, logs=None):
        score = f1_score(self.y, self.model.predict(self.x, verbose=0).argmax(1), average="macro")
        print(f"  epoch {epoch + 1}: validation macro F1 {score:.3f}", flush=True)
        if score > self.best:
            self.best, self.weights = score, self.model.get_weights()


def main(folder):
    tf.keras.utils.set_random_seed(0)
    x, y, photos = load(folder)
    rest, test = split(x, y, photos, 42)
    train, check = split(x[rest], y[rest], photos[rest], 1)
    train, check = rest[train], rest[check]
    counts = np.bincount(y[train])
    weights = {i: float((len(train) / (3 * n)) ** 0.5) for i, n in enumerate(counts)}  # rare classes count more

    model, base = build()
    best = KeepBest(x[check], y[check])
    for trainable, rate, epochs in ((False, 1e-3, 5), (True, 1e-4, 10)):
        base.trainable = trainable
        model.compile(tf.keras.optimizers.Adam(rate), "sparse_categorical_crossentropy")
        model.fit(x[train], y[train], epochs=epochs, batch_size=32, class_weight=weights, verbose=0, callbacks=[best])
    model.set_weights(best.weights)

    # Save without the random training layers, then test the saved file itself.
    inputs = tf.keras.Input((CROP_SIZE, CROP_SIZE, 3), batch_size=1)
    live = tf.keras.Model(inputs, model.layers[-1](base(inputs, training=False)))
    MODELS.mkdir(exist_ok=True)
    (MODELS / "mask.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(live).convert())
    saved = MaskClassifier()
    test_crops = x[test][..., ::-1].astype("uint8")  # back to BGR, as in live use
    guess = np.array([saved.predict(crop).argmax() for crop in test_crops])
    report = classification_report(y[test], guess, target_names=LABELS, output_dict=True, digits=3)
    result = {
        "train_faces": len(train), "validation_faces": len(check), "test_faces": len(test),
        "accuracy": round(accuracy_score(y[test], guess), 3),
        "macro_f1": round(f1_score(y[test], guess, average="macro"), 3),
        "f1": {name: round(report[name]["f1-score"], 3) for name in LABELS},
        "confusion_matrix": {"rows_are_true": LABELS, "values": confusion_matrix(y[test], guess).tolist()},
    }
    (MODELS / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
