"""
alert_system.py
────────────────────────────────────────────────────────────────
Alert engine for mask compliance violations.

Triggers:
  • Email notification when consecutive violations exceed threshold
  • Visual overlay pulse on the live feed
  • SocketIO push to the dashboard (handled in app.py)
"""

import smtplib, logging, time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from collections import deque
from config import (
    ALERT_EMAIL_ENABLED, ALERT_EMAIL_FROM, ALERT_EMAIL_TO,
    ALERT_EMAIL_PASS, ALERT_SMTP_HOST, ALERT_SMTP_PORT,
    VIOLATION_THRESHOLD,
)

logger = logging.getLogger(__name__)


class AlertSystem:
    def __init__(self):
        self._violation_window: deque = deque(maxlen=VIOLATION_THRESHOLD * 2)
        self._last_email_time: float  = 0.0
        self._email_cooldown: float   = 300.0   # seconds between emails

    # ── Public API ───────────────────────────────────────────

    def process(self, label: str, person: str, frame_time: float) -> bool:
        """
        Called for every detection event.
        Returns True when an alert should be shown on-screen.
        """
        is_violation = label != "Proper Mask"
        self._violation_window.append(is_violation)

        recent_violations = sum(self._violation_window)
        should_alert = recent_violations >= VIOLATION_THRESHOLD

        if should_alert and ALERT_EMAIL_ENABLED:
            self._maybe_send_email(label, person)

        return should_alert

    def clear_window(self):
        self._violation_window.clear()

    # ── Email ─────────────────────────────────────────────────

    def _maybe_send_email(self, label: str, person: str):
        now = time.time()
        if now - self._last_email_time < self._email_cooldown:
            return

        self._last_email_time = now
        try:
            self._send_email(label, person)
            logger.info(f"[Alert] Email sent for {person} — {label}")
        except Exception as e:
            logger.error(f"[Alert] Email failed: {e}")

    def _send_email(self, label: str, person: str):
        from datetime import datetime

        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"⚠️ Safety Alert — Mask Violation Detected"
        msg["From"]    = ALERT_EMAIL_FROM
        msg["To"]      = ALERT_EMAIL_TO

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        body_html = f"""
        <html><body style="font-family:sans-serif;color:#222;">
          <h2 style="color:#e74c3c;">⚠️ Mask Compliance Alert</h2>
          <table style="border-collapse:collapse;width:400px">
            <tr><td style="padding:8px;background:#f8f8f8;font-weight:600">Person</td>
                <td style="padding:8px">{person}</td></tr>
            <tr><td style="padding:8px;background:#f8f8f8;font-weight:600">Violation</td>
                <td style="padding:8px;color:#e74c3c">{label}</td></tr>
            <tr><td style="padding:8px;background:#f8f8f8;font-weight:600">Time</td>
                <td style="padding:8px">{timestamp}</td></tr>
            <tr><td style="padding:8px;background:#f8f8f8;font-weight:600">Threshold</td>
                <td style="padding:8px">{VIOLATION_THRESHOLD} violations triggered</td></tr>
          </table>
          <p style="color:#888;font-size:12px;margin-top:20px">
            Smart Safety Compliance System — Auto-generated alert
          </p>
        </body></html>
        """
        msg.attach(MIMEText(body_html, "html"))

        with smtplib.SMTP(ALERT_SMTP_HOST, ALERT_SMTP_PORT) as s:
            s.starttls()
            s.login(ALERT_EMAIL_FROM, ALERT_EMAIL_PASS)
            s.sendmail(ALERT_EMAIL_FROM, ALERT_EMAIL_TO, msg.as_string())
