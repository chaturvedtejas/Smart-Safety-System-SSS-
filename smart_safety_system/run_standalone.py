"""
run_standalone.py
────────────────────────────────────────────────────────────────
Run the detection system without Flask — shows a local OpenCV
window with the annotated live feed.

Useful for:
  • Testing before deploying the web server
  • Demos without internet access
  • Benchmarking inference speed

Controls:
  Q  — quit
  S  — save current frame snapshot
  R  — register the currently visible face (prompts for name in terminal)
"""

import cv2, time, os, argparse
import numpy as np
from detector     import Detector
from database     import EventDB
from alert_system import AlertSystem
from config       import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT


def run(source=None, save_video=False):
    det     = Detector(enable_recognition=True)
    db      = EventDB()
    alerts  = AlertSystem()

    src = source if source else CAMERA_INDEX
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("output.mp4", fourcc, 20.0, (FRAME_WIDTH, FRAME_HEIGHT))

    prev_time = time.time()
    frame_no  = 0

    print("\n[✓] Detection running. Press Q to quit, S to snapshot, R to register face.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Frame grab failed — check camera source")
            break

        frame_no += 1
        if frame_no % 2 != 0:   # Process every other frame
            continue

        annotated, results = det.process_frame(frame.copy(), annotate=True)

        fps = 1.0 / max(time.time() - prev_time, 1e-5)
        prev_time = time.time()
        Detector.draw_hud(annotated, results, fps)

        for r in results:
            event_id = db.log_event(
                label=r.label, confidence=r.mask_conf,
                person=r.person, face_conf=r.face_conf, bbox=r.bbox,
            )
            if r.label != "Proper Mask":
                db.log_snapshot(event_id, frame)
            alerts.process(r.label, r.person, time.time())

        if writer:
            writer.write(annotated)

        cv2.imshow("Smart Safety System  [Q=quit  S=snapshot  R=register]", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("s"):
            fname = f"snapshot_{int(time.time())}.jpg"
            cv2.imwrite(fname, annotated)
            print(f"[✓] Snapshot saved: {fname}")

        elif key == ord("r"):
            name = input("Enter name to register: ").strip()
            if name and results:
                # Register all detected faces in the current frame
                import cv2 as _cv2
                rgb = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
                for r in results:
                    x1, y1, x2, y2 = r.bbox
                    crop = rgb[y1:y2, x1:x2]
                    ok = det.recognizer.register(name, crop)
                    print(f"  [{'✓' if ok else '✗'}] Registered {name}")
            elif not results:
                print("  [!] No faces detected in current frame")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("\n[✓] Session ended")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Safety System — standalone mode")
    parser.add_argument("--source", default=None, help="Video source: camera index or file path")
    parser.add_argument("--save",   action="store_true", help="Save output to output.mp4")
    args = parser.parse_args()
    run(source=args.source, save_video=args.save)
