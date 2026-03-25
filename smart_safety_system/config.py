import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Model paths ──────────────────────────────────────────────
MASK_MODEL_PATH     = os.path.join(BASE_DIR, "models", "mask_classifier.h5")
FACE_DB_PATH        = os.path.join(BASE_DIR, "models", "face_embeddings.pkl")

# ── Dataset paths ────────────────────────────────────────────
DATASET_PATH        = os.path.join(BASE_DIR, "data")
TRAIN_PATH          = os.path.join(DATASET_PATH, "train")
VAL_PATH            = os.path.join(DATASET_PATH, "val")
TEST_PATH           = os.path.join(DATASET_PATH, "test")

# ── Classes ──────────────────────────────────────────────────
CLASSES             = ["no_mask", "improper_mask", "proper_mask"]
CLASS_LABELS        = {0: "No Mask", 1: "Improper Mask", 2: "Proper Mask"}
CLASS_COLORS        = {
    "No Mask":       (0,   0,   255),   # Red (BGR)
    "Improper Mask": (0,   165, 255),   # Orange
    "Proper Mask":   (0,   200, 0  ),   # Green
}

# ── Training hyperparameters ─────────────────────────────────
IMG_SIZE            = (224, 224)
BATCH_SIZE          = 32
EPOCHS              = 30
LEARNING_RATE       = 1e-4
FINE_TUNE_LR        = 1e-5
FINE_TUNE_AT        = 100           # Unfreeze from this layer onward

# ── Face recognition ─────────────────────────────────────────
FACE_RECOGNITION_THRESHOLD  = 0.55  # cosine distance; lower = stricter
FACE_EMBEDDING_MODEL        = "Facenet512"
DETECTOR_BACKEND            = "mtcnn"

# ── Alert system ─────────────────────────────────────────────
ALERT_EMAIL_ENABLED = False
ALERT_EMAIL_FROM    = "your_email@gmail.com"
ALERT_EMAIL_TO      = "admin@example.com"
ALERT_EMAIL_PASS    = "your_app_password"
ALERT_SMTP_HOST     = "smtp.gmail.com"
ALERT_SMTP_PORT     = 587
VIOLATION_THRESHOLD = 3             # Violations before email fires

# ── Database ─────────────────────────────────────────────────
DB_PATH             = os.path.join(BASE_DIR, "database", "events.db")

# ── Flask ────────────────────────────────────────────────────
FLASK_HOST          = "0.0.0.0"
FLASK_PORT          = 5000
SECRET_KEY          = "smart-safety-secret-2024"

# ── Video ────────────────────────────────────────────────────
CAMERA_INDEX        = 0             # 0 = default webcam
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480
CONFIDENCE_THRESHOLD = 0.70         # Min CNN confidence to annotate
