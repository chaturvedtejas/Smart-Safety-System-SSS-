"""
detector.py
────────────────────────────────────────────────────────────────
Detection pipeline:
  1. MTCNN → detect all faces in frame
  2. MobileNetV3  → classify each face crop (3-class mask)
  3. FaceNet512   → identify person from face embedding
  4. Annotate frame with bounding boxes + labels
  5. Return structured DetectionResult list
"""

import cv2, logging
import numpy as np
import tensorflow as tf
from mtcnn import MTCNN
from dataclasses import dataclass, field
from config import (
    IMG_SIZE, CLASSES, CLASS_LABELS, CLASS_COLORS,
    CONFIDENCE_THRESHOLD, MASK_MODEL_PATH,
)
from face_recognizer import FaceRecognizer

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    bbox:       tuple[int, int, int, int]   # (x1, y1, x2, y2)
    label:      str
    mask_conf:  float
    person:     str  = "Unknown"
    face_conf:  float = 0.0


class Detector:
    def __init__(self, enable_recognition: bool = True):
        logger.info("[Detector] Loading MTCNN face detector …")
        self.face_detector = MTCNN()

        logger.info("[Detector] Loading mask classifier …")
        self.mask_model = tf.keras.models.load_model(MASK_MODEL_PATH)

        self.recognizer = None
        if enable_recognition:
            logger.info("[Detector] Initialising face recognizer …")
            self.recognizer = FaceRecognizer()

        logger.info("[Detector] Ready ✓")

    # ── Main entry point ──────────────────────────────────────

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        annotate: bool = True,
    ) -> tuple[np.ndarray, list[DetectionResult]]:
        """
        Process a single BGR frame.

        Returns:
            annotated_frame (BGR), list of DetectionResult
        """
        rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        faces  = self.face_detector.detect_faces(rgb)
        results: list[DetectionResult] = []

        for face in faces:
            if face["confidence"] < 0.90:
                continue

            x, y, w, h = face["box"]
            x, y = max(0, x), max(0, y)
            x2, y2 = x + w, y + h

            face_crop = rgb[y:y2, x:x2]
            if face_crop.size == 0:
                continue

            # ── Mask classification ───────────────────────────
            label, mask_conf = self._classify_mask(face_crop)

            # ── Face recognition ──────────────────────────────
            person, face_conf = ("Unknown", 0.0)
            if self.recognizer is not None:
                person, face_conf = self.recognizer.identify(face_crop)

            dr = DetectionResult(
                bbox=(x, y, x2, y2),
                label=label,
                mask_conf=mask_conf,
                person=person,
                face_conf=face_conf,
            )
            results.append(dr)

            if annotate:
                self._draw_annotation(frame_bgr, dr)

        return frame_bgr, results

    # ── Mask classification ───────────────────────────────────

    def _classify_mask(self, face_crop_rgb: np.ndarray) -> tuple[str, float]:
        resized = cv2.resize(face_crop_rgb, IMG_SIZE)
        tensor  = np.expand_dims(resized.astype("float32") / 255.0, axis=0)
        probs   = self.mask_model.predict(tensor, verbose=0)[0]
        idx     = int(np.argmax(probs))
        conf    = float(probs[idx])

        if conf < CONFIDENCE_THRESHOLD:
            return "Proper Mask", conf   # Uncertain → assume compliant

        return CLASS_LABELS[idx], conf

    # ── Frame annotation ─────────────────────────────────────

    def _draw_annotation(self, frame: np.ndarray, dr: DetectionResult):
        x1, y1, x2, y2 = dr.bbox
        color = CLASS_COLORS.get(dr.label, (128, 128, 128))

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background pill
        label_text = f"{dr.label} {dr.mask_conf:.0%}"
        if dr.person != "Unknown":
            label_text = f"{dr.person}  |  {dr.label} {dr.mask_conf:.0%}"

        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            frame, label_text,
            (x1 + 4, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Alert flash border for violations
        if dr.label != "Proper Mask":
            h_frame, w_frame = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w_frame - 1, h_frame - 1), (0, 0, 220), 3)

    # ── Overlay HUD ───────────────────────────────────────────

    @staticmethod
    def draw_hud(frame: np.ndarray, results: list[DetectionResult], fps: float):
        total      = len(results)
        compliant  = sum(1 for r in results if r.label == "Proper Mask")
        violations = total - compliant
        pct        = (compliant / total * 100) if total else 100.0

        lines = [
            f"Faces   : {total}",
            f"Compliant: {compliant}",
            f"Violations: {violations}",
            f"Compliance: {pct:.0f}%",
            f"FPS: {fps:.1f}",
        ]
        x, y0 = 10, 26
        for i, line in enumerate(lines):
            color = (0, 200, 0) if "Compliance" not in line else (
                (0, 200, 0) if pct >= 80 else (0, 165, 255) if pct >= 50 else (0, 0, 220)
            )
            cv2.putText(
                frame, line, (x, y0 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
            )
