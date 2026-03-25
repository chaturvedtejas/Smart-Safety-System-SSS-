"""
face_recognizer.py
────────────────────────────────────────────────────────────────
Face recognition using DeepFace (FaceNet512 backend).

Key features:
  • Register new faces and store their embeddings
  • Identify faces from a cropped ROI
  • Cosine similarity matching
  • Works even with partial occlusion (mask on)
"""

import os, pickle, logging
import numpy as np
from deepface import DeepFace
from config import FACE_DB_PATH, FACE_RECOGNITION_THRESHOLD, FACE_EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class FaceRecognizer:
    def __init__(self):
        self.db: dict[str, list[np.ndarray]] = {}   # name → [embedding, ...]
        self._load_db()

    # ── Persistence ──────────────────────────────────────────

    def _load_db(self):
        if os.path.exists(FACE_DB_PATH):
            with open(FACE_DB_PATH, "rb") as f:
                self.db = pickle.load(f)
            logger.info(f"[FaceRecognizer] Loaded {len(self.db)} identities")
        else:
            logger.info("[FaceRecognizer] No DB found — starting fresh")

    def _save_db(self):
        os.makedirs(os.path.dirname(FACE_DB_PATH), exist_ok=True)
        with open(FACE_DB_PATH, "wb") as f:
            pickle.dump(self.db, f)

    # ── Embedding extraction ─────────────────────────────────

    def _get_embedding(self, img_array: np.ndarray) -> np.ndarray | None:
        """
        Extract 512-D face embedding from an RGB image array.
        Returns None if DeepFace cannot find a face.
        """
        try:
            result = DeepFace.represent(
                img_path=img_array,
                model_name=FACE_EMBEDDING_MODEL,
                enforce_detection=True,
                detector_backend="skip",   # Assume ROI is already cropped face
            )
            emb = np.array(result[0]["embedding"])
            return emb / np.linalg.norm(emb)   # L2-normalise
        except Exception as e:
            logger.debug(f"[FaceRecognizer] Embedding failed: {e}")
            return None

    # ── Cosine distance ──────────────────────────────────────

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        return 1.0 - float(np.dot(a, b))

    # ── Public API ───────────────────────────────────────────

    def register(self, name: str, face_img: np.ndarray) -> bool:
        """
        Register a new face for a person.
        Calling multiple times for the same name adds more samples
        (increases robustness).
        """
        emb = self._get_embedding(face_img)
        if emb is None:
            logger.warning(f"[FaceRecognizer] Could not extract embedding for '{name}'")
            return False

        self.db.setdefault(name, []).append(emb)
        self._save_db()
        logger.info(f"[FaceRecognizer] Registered '{name}' ({len(self.db[name])} samples)")
        return True

    def identify(self, face_img: np.ndarray) -> tuple[str, float]:
        """
        Identify a face against the registered database.

        Returns:
            (name, confidence)  — name is "Unknown" if no match above threshold.
            confidence is 0..1  (1 = perfect match)
        """
        if not self.db:
            return "Unknown", 0.0

        emb = self._get_embedding(face_img)
        if emb is None:
            return "Unknown", 0.0

        best_name = "Unknown"
        best_dist = float("inf")

        for name, embeddings in self.db.items():
            # Average distance to all stored samples for this person
            dists = [self._cosine_distance(emb, e) for e in embeddings]
            avg_dist = np.mean(dists)
            if avg_dist < best_dist:
                best_dist = avg_dist
                best_name = name

        if best_dist > FACE_RECOGNITION_THRESHOLD:
            return "Unknown", 0.0

        confidence = round(1.0 - best_dist, 3)
        return best_name, confidence

    def list_registered(self) -> list[str]:
        return list(self.db.keys())

    def remove(self, name: str) -> bool:
        if name in self.db:
            del self.db[name]
            self._save_db()
            return True
        return False

    def clear(self):
        self.db.clear()
        self._save_db()


# ── CLI utility: register faces from a folder ────────────────

def register_from_folder(folder: str, recognizer: FaceRecognizer | None = None):
    """
    folder/
      ├── Alice/  ← subfolder name becomes the identity label
      │   ├── 01.jpg
      │   └── 02.jpg
      └── Bob/
          └── 01.jpg
    """
    import cv2
    if recognizer is None:
        recognizer = FaceRecognizer()

    for person in os.listdir(folder):
        person_dir = os.path.join(folder, person)
        if not os.path.isdir(person_dir):
            continue
        for fname in os.listdir(person_dir):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(person_dir, fname)
            img  = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            ok   = recognizer.register(person, img)
            status = "✓" if ok else "✗"
            print(f"  [{status}] {person}/{fname}")

    print(f"\n[✓] Done — {len(recognizer.list_registered())} identities in DB")
    return recognizer


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python face_recognizer.py <faces_folder>")
        sys.exit(1)

    rec = FaceRecognizer()
    register_from_folder(sys.argv[1], rec)
    print("Registered:", rec.list_registered())
