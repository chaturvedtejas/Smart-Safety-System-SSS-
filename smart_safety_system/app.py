"""
app.py
────────────────────────────────────────────────────────────────
Flask + Flask-SocketIO backend.

Routes:
  GET  /                   → Dashboard HTML
  GET  /video_feed         → MJPEG stream
  GET  /api/stats          → Live summary JSON
  GET  /api/events         → Recent 50 events
  GET  /api/hourly         → Hourly compliance data
  GET  /api/persons        → Per-person stats
  POST /api/register_face  → Register a new identity (form: name + image)
  GET  /api/snapshot/<id>  → Base64 snapshot for an event

SocketIO events pushed to dashboard:
  "detection" → {label, person, confidence, timestamp}
  "alert"     → {message, person, label}
  "stats"     → live_summary dict
"""

import os, time, threading, logging, base64
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, render_template, send_from_directory
from flask_socketio import SocketIO

from config import (
    FLASK_HOST, FLASK_PORT, SECRET_KEY,
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
)
from detector    import Detector
from database    import EventDB
from alert_system import AlertSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app       = Flask(__name__)
app.config["SECRET_KEY"] = SECRET_KEY
socketio  = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# ── Shared state ─────────────────────────────────────────────
db          = EventDB()
alerts_sys  = AlertSystem()
detector    = None        # Lazy-loaded on first camera request
cap         = None
frame_lock  = threading.Lock()
latest_frame: bytes | None = None
_detector_ready = False


def get_detector():
    global detector, _detector_ready
    if not _detector_ready:
        detector = Detector(enable_recognition=True)
        _detector_ready = True
    return detector


# ── Camera thread ─────────────────────────────────────────────

def camera_loop():
    global cap, latest_frame
    det = get_detector()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # ── Inference every other frame for performance ───────
        fps = 1.0 / max(time.time() - prev_time, 1e-5)
        prev_time = time.time()

        annotated, results = det.process_frame(frame.copy(), annotate=True)
        Detector.draw_hud(annotated, results, fps)

        # ── Log & emit ────────────────────────────────────────
        for r in results:
            event_id = db.log_event(
                label=r.label,
                confidence=r.mask_conf,
                person=r.person,
                face_conf=r.face_conf,
                bbox=r.bbox,
            )
            if r.label != "Proper Mask":
                db.log_snapshot(event_id, frame)

            should_alert = alerts_sys.process(r.label, r.person, time.time())

            socketio.emit("detection", {
                "label":      r.label,
                "person":     r.person,
                "confidence": round(r.mask_conf, 3),
                "face_conf":  round(r.face_conf, 3),
                "timestamp":  time.strftime("%H:%M:%S"),
                "alert":      should_alert,
            })

            if should_alert:
                socketio.emit("alert", {
                    "message": f"Violation detected: {r.label}",
                    "person":  r.person,
                    "label":   r.label,
                })

        # Emit live stats every second
        if int(time.time()) % 2 == 0:
            socketio.emit("stats", db.live_summary())

        # ── MJPEG encode ──────────────────────────────────────
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with frame_lock:
            latest_frame = buf.tobytes()

        time.sleep(0.03)   # ~30 fps cap


def gen_frames():
    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )
        time.sleep(0.03)


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/stats")
def api_stats():
    return jsonify(db.live_summary())


@app.route("/api/events")
def api_events():
    limit = int(request.args.get("limit", 50))
    return jsonify(db.recent_events(limit))


@app.route("/api/hourly")
def api_hourly():
    return jsonify(db.hourly_stats())


@app.route("/api/persons")
def api_persons():
    return jsonify(db.person_stats())


@app.route("/api/snapshot/<int:event_id>")
def api_snapshot(event_id: int):
    b64 = db.snapshot_for_event(event_id)
    if b64 is None:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"image": b64})


@app.route("/api/register_face", methods=["POST"])
def api_register_face():
    name = request.form.get("name", "").strip()
    if not name:
        return jsonify({"error": "Name required"}), 400

    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "Image required"}), 400

    buf  = np.frombuffer(file.read(), np.uint8)
    img  = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    det  = get_detector()
    ok   = det.recognizer.register(name, img)
    if not ok:
        return jsonify({"error": "Could not extract face embedding"}), 422

    return jsonify({"status": "ok", "name": name})


# ── Start ─────────────────────────────────────────────────────

if __name__ == "__main__":
    cam_thread = threading.Thread(target=camera_loop, daemon=True)
    cam_thread.start()
    logger.info(f"[App] Dashboard → http://{FLASK_HOST}:{FLASK_PORT}")
    socketio.run(app, host=FLASK_HOST, port=FLASK_PORT, debug=False)
