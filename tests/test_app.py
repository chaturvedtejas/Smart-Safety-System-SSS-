import io
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from alert_system import AlertSystem
from app import create_app
from database import EventDB
from vision import EventFilter, Face, MaskClassifier, Vision, crop_face, draw, overlap

BOX = (10, 10, 60, 60)
FRAME = np.zeros((120, 160, 3), "uint8")


class FakeVision:
    faces, error, registered = [], None, None

    def analyse(self, image):
        return self.faces

    def register(self, name, image):
        self.registered = name
        return self.error


@pytest.fixture
def db(tmp_path):
    return EventDB(tmp_path / "sub" / "events.db")


@pytest.fixture
def setup(db):
    vision = FakeVision()
    app, socketio = create_app(vision, db, AlertSystem(threshold=2, email=False))
    return app, socketio, vision, db


def photo():
    return io.BytesIO(cv2.imencode(".png", FRAME)[1].tobytes())


def test_empty_database_works(setup):
    client = setup[0].test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/stats").json == {
        "total": 0, "proper": 0, "improper": 0, "no_mask": 0, "compliance_pct": None}
    for path in ("events", "hourly", "persons"):
        assert client.get(f"/api/{path}").json == []


def test_summary_counts_only_recent_events(db):
    now = datetime.now()
    db.log_event("Proper Mask", 0.9, when=now)
    db.log_event("No Mask", 0.9, "Asha", when=now)
    db.log_event("No Mask", 0.9, when=now - timedelta(minutes=6))
    assert db.summary() == {"total": 2, "proper": 1, "improper": 0, "no_mask": 1, "compliance_pct": 50.0}
    assert db.person_stats() == [{"person": "Asha", "total": 1, "violations": 1}]


def test_one_visitor_is_one_event(setup):
    app, socketio, vision, db = setup
    browser = socketio.test_client(app)
    camera = app.extensions["camera"]
    vision.faces = [Face(BOX, "No Mask", 0.9)]
    for i in range(30):
        camera.handle(FRAME.copy(), i / 30)
    assert len(db.recent_events()) == 1
    vision.faces = [Face(BOX, "Improper Mask", 0.8)]
    for i in range(30, 60):
        camera.handle(FRAME.copy(), i / 30)
    assert [e["label"] for e in db.recent_events()] == ["Improper Mask", "No Mask"]
    assert [m["name"] for m in browser.get_received()].count("alert") == 1

    client = app.test_client()
    event = client.get("/api/events?limit=1").json[0]
    assert client.get(f"/api/snapshot/{event['id']}").mimetype == "image/jpeg"
    assert client.get("/api/snapshot/999").status_code == 404


def test_filter_ignores_flicker_and_unsure_and_repeats_later():
    events = EventFilter(every=10)
    labels = ["No Mask", "Proper Mask"] * 5 + ["Unsure"] * 5
    assert not [e for i, label in enumerate(labels) for e in events.new_events([Face(BOX, label, 0.9)], i / 30)]
    seen = [i for i in range(12) if events.new_events([Face(BOX, "No Mask", 0.9)], 1 + i * 0.9)]
    assert len(seen) == 1
    assert events.new_events([Face(BOX, "No Mask", 0.9)], 13.5)


def test_overlap():
    assert overlap(BOX, BOX) == 1
    assert overlap(BOX, (100, 100, 120, 120)) == 0


def test_alert_needs_enough_violations_within_a_minute():
    alerts = AlertSystem(threshold=2, email=False)
    assert not alerts.process("No Mask", "x", 0)
    assert not alerts.process("No Mask", "x", 61)
    assert not alerts.process("Proper Mask", "x", 62)
    assert alerts.process("No Mask", "x", 63)


@pytest.mark.parametrize("name,image,origin,status", [
    ("Asha", True, None, 200), ("", True, None, 400), ("a" * 61, True, None, 400), ("Asha", False, None, 400),
    ("Asha", True, "http://evil.example", 403)])
def test_register_checks_input(setup, name, image, origin, status):
    app, _, vision, _ = setup
    data = {"name": name, "image": (photo() if image else io.BytesIO(b"not a photo"), "me.png")}
    answer = app.test_client().post("/api/register_face", data=data, headers={"Origin": origin} if origin else {})
    assert answer.status_code == status
    assert (vision.registered == "Asha") == (status == 200)


def test_register_reports_problem(setup):
    setup[2].error = "The photo must show exactly one face, but 0 were found."
    answer = setup[0].test_client().post("/api/register_face", data={"name": "Asha", "image": (photo(), "me.png")})
    assert answer.status_code == 422 and "exactly one face" in answer.json["error"]


def test_real_models_run(tmp_path):
    chances = MaskClassifier().predict(crop_face(FRAME, (0, 0, 40, 40)))
    assert chances.shape == (3,) and chances.sum() == pytest.approx(1, abs=0.01)
    assert Vision(tmp_path / "faces.npz").analyse(FRAME) == []
    assert draw(FRAME.copy(), [Face(BOX, "No Mask", 0.9, "Asha")]).any()
