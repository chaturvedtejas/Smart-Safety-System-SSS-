"""Raises an alert after several violations within a minute, and can send it by email."""
import logging
import smtplib
import threading
import time
from collections import deque
from email.message import EmailMessage

import config

log = logging.getLogger(__name__)
WINDOW_SEC = 60
EMAIL_PAUSE_SEC = 300


class AlertSystem:
    def __init__(self, threshold=config.VIOLATION_THRESHOLD, email=config.ALERT_EMAIL_ENABLED):
        self.threshold = threshold
        self.email = email
        self.violations = deque()
        self.last_email = float("-inf")

    def process(self, label, person, now):
        """Call once per event. Returns True when the dashboard should show an alert."""
        while self.violations and now - self.violations[0] > WINDOW_SEC:
            self.violations.popleft()
        if label == "Proper Mask":
            return False
        self.violations.append(now)
        if len(self.violations) < self.threshold:
            return False
        if self.email and now - self.last_email >= EMAIL_PAUSE_SEC:
            self.last_email = now
            # A slow mail server must not freeze the camera.
            threading.Thread(target=send_email, args=(label, person), daemon=True).start()
        return True


def send_email(label, person):
    message = EmailMessage()
    message["Subject"] = "Mask safety alert"
    message["From"] = config.ALERT_EMAIL_FROM
    message["To"] = config.ALERT_EMAIL_TO
    message.set_content(f"Person: {person}\nResult: {label}\nTime: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    try:
        with smtplib.SMTP(config.ALERT_SMTP_HOST, config.ALERT_SMTP_PORT, timeout=20) as server:
            server.starttls()
            server.login(config.ALERT_EMAIL_FROM, config.ALERT_EMAIL_PASS)
            server.send_message(message)
    except (OSError, smtplib.SMTPException) as error:
        log.error("The alert email could not be sent: %s", error)
