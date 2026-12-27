"""All settings. Each one can be changed with an environment variable of the same name."""
import os
from pathlib import Path

ROOT = Path(__file__).parent


def flag(name):
    return os.getenv(name, "").lower() in ("1", "true", "yes")


# "0" is the first webcam. A video file or an rtsp:// address also works.
CAMERA = os.getenv("CAMERA", "0")
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "database" / "events.db"))
FACES_PATH = Path(os.getenv("FACES_PATH", ROOT / "database" / "faces.npz"))
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))

MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.6"))  # below this the result is "Unsure"
LOG_EVERY_SEC = float(os.getenv("LOG_EVERY_SEC", "10"))  # log a face again after this long

# Email alerts
ALERT_EMAIL_ENABLED = flag("ALERT_EMAIL_ENABLED")
ALERT_EMAIL_FROM = os.getenv("ALERT_EMAIL_FROM", "")
ALERT_EMAIL_TO = os.getenv("ALERT_EMAIL_TO", "")
ALERT_EMAIL_PASS = os.getenv("ALERT_EMAIL_PASS", "")
ALERT_SMTP_HOST = os.getenv("ALERT_SMTP_HOST", "smtp.gmail.com")
ALERT_SMTP_PORT = int(os.getenv("ALERT_SMTP_PORT", "587"))
VIOLATION_THRESHOLD = int(os.getenv("VIOLATION_THRESHOLD", "3"))  # violations within a minute before an alert
