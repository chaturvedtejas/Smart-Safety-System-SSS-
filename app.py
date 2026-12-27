"""Smart Safety System: watches a camera, checks masks and shows a live dashboard."""
import logging
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from flask_socketio import SocketIO

import config
from alert_system import AlertSystem
from database import EventDB
from vision import EventFilter, Vision, draw

log = logging.getLogger(__name__)


def to_jpeg(image, quality=80):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Camera:
    """Reads the camera in one background thread, however many people watch."""

    def __init__(self, vision, vision_lock, db, alerts, emit):
        self.vision, self.vision_lock, self.db, self.alerts, self.emit = vision, vision_lock, db, alerts, emit
        self.filter = EventFilter(config.LOG_EVERY_SEC)
        self.jpeg = None
        self.new_frame = threading.Condition()

    def handle(self, frame, now):
        with self.vision_lock:
            faces = self.vision.analyse(frame)
        for face in self.filter.new_events(faces, now):
            snapshot = to_jpeg(frame, 70) if face.label != "Proper Mask" else None
            self.db.log_event(face.label, face.confidence, face.person, snapshot)
            self.emit("detection", {"label": face.label, "person": face.person,
                                    "confidence": round(face.confidence, 3), "timestamp": time.strftime("%H:%M:%S")})
            if self.alerts.process(face.label, face.person, now):
                self.emit("alert", {"person": face.person, "label": face.label})
            self.emit("stats", self.db.summary())
        with self.new_frame:
            self.jpeg = to_jpeg(draw(frame, faces))
            self.new_frame.notify_all()

    def run(self, source):
        live = source.isdigit() or "://" in source
        while True:
            capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
            pause = 0 if live else 1 / (capture.get(cv2.CAP_PROP_FPS) or 25)
            while True:
                started = time.monotonic()
                ok, frame = capture.read()
                if not ok:
                    break
                try:
                    self.handle(frame, started)
                except Exception:
                    log.exception("A frame could not be processed")
                time.sleep(max(0, pause - (time.monotonic() - started)))
            capture.release()
            if not live:
                log.info("The video has ended")
                return
            log.warning("The camera is not available. Trying again in 5 seconds.")
            time.sleep(5)

    def stream(self):
        while True:
            with self.new_frame:
                self.new_frame.wait(timeout=5)
                jpeg = self.jpeg
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


def create_app(vision=None, db=None, alerts=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    socketio = SocketIO(app, async_mode="threading")  # accepts only pages from this same address
    vision = vision or Vision(config.FACES_PATH, config.MIN_CONFIDENCE)
    db = db or EventDB(config.DB_PATH)
    vision_lock = threading.Lock()
    camera = Camera(vision, vision_lock, db, alerts or AlertSystem(), socketio.emit)
    app.extensions["camera"] = camera

    @app.get("/")
    def index():
        return render_template("dashboard.html")

    @app.get("/video_feed")
    def video_feed():
        return Response(camera.stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/stats")
    def stats():
        return jsonify(db.summary())

    @app.get("/api/events")
    def events():
        limit = request.args.get("limit", 50, type=int)
        return jsonify(db.recent_events(min(max(limit, 1), 500)))

    @app.get("/api/hourly")
    def hourly():
        return jsonify(db.hourly_stats())

    @app.get("/api/persons")
    def persons():
        return jsonify(db.person_stats())

    @app.get("/api/snapshot/<int:event_id>")
    def snapshot(event_id):
        picture = db.snapshot(event_id)
        if picture is None:
            return jsonify(error="There is no picture for this event."), 404
        return Response(picture, mimetype="image/jpeg")

    @app.post("/api/register_face")
    def register_face():
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            return jsonify(error="This request came from another website."), 403
        name = " ".join(request.form.get("name", "").split())
        if not name or len(name) > 60:
            return jsonify(error="Enter a name of up to 60 characters."), 400
        file = request.files.get("image")
        data = np.frombuffer(file.read() if file else b"", np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            return jsonify(error="Choose a JPG or PNG photo."), 400
        with vision_lock:
            error = vision.register(name, image)
        if error:
            return jsonify(error=error), 422
        return jsonify(status="ok", name=name)

    return app, socketio


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app, socketio = create_app()
    threading.Thread(target=app.extensions["camera"].run, args=(config.CAMERA,), daemon=True).start()
    log.info("Dashboard: http://%s:%s", config.HOST, config.PORT)
    socketio.run(app, host=config.HOST, port=config.PORT, allow_unsafe_werkzeug=True)
