"""
Goat Monitor: detect, count, and (optionally) classify breed + gender in real time,
and send reports/alerts to the farmer's phone via Telegram.

Install first:
    pip install ultralytics opencv-python requests

Press 'q' in the video window to quit.
"""

import threading
import time
from collections import Counter, defaultdict

import cv2
import requests
from ultralytics import YOLO

# ---------------- SETTINGS (edit these) ----------------
SOURCE = 0                      # 0 = webcam, or "shed_video.mp4", or an RTSP/CCTV URL
DETECTOR_PATH = "yolov8n.pt"    # later replace with your trained goat detector, e.g. "runs/detect/train/weights/best.pt"
TARGET_NAMES = {"goat", "sheep"}  # COCO has no "goat" class; goats are often detected as "sheep"
CONF = 0.4                      # detection confidence threshold

BREED_MODEL_PATH = None         # e.g. "runs/classify/breed/weights/best.pt"  (None = skip)
GENDER_MODEL_PATH = None        # e.g. "runs/classify/gender/weights/best.pt" (None = skip)
CLASSIFY_MIN_CONF = 0.5         # ignore weak classifier guesses
CLASSIFY_EVERY = 15             # classify each goat every N frames (saves CPU)
MIN_TRACK_FRAMES = 15           # a goat must be tracked this long to be counted (avoids false counts)

EXPECTED_COUNT = None           # e.g. 25 -> alert if fewer goats are visible for a while
MISSING_AFTER_SECONDS = 30
REPORT_EVERY_SECONDS = 600      # periodic report to phone (10 minutes)
ALERT_COOLDOWN = 300            # min gap between "missing goat" alerts

BOT_TOKEN = "9038891680:AAHFMx0Mab1khYY1_sZqSO3Q600fV8Wpck0"
CHAT_ID = "5028922781"
# --------------------------------------------------------


def send_telegram(text, frame=None):
    """Send a text (and optional photo) to the phone. Runs in a thread."""
    def _send():
        try:
            if frame is not None:
                cv2.imwrite("report.jpg", frame)
                with open("report.jpg", "rb") as photo:
                    r = requests.post(
                        f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                        data={"chat_id": CHAT_ID, "caption": text},
                        files={"photo": photo},
                        timeout=20,
                    )
            else:
                r = requests.post(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                    data={"chat_id": CHAT_ID, "text": text},
                    timeout=20,
                )
            print("Sent to phone." if r.ok else f"Telegram error: {r.text}")
        except requests.RequestException as error:
            print("Could not send:", error)

    threading.Thread(target=_send, daemon=True).start()


def classify(model, crop):
    """Run a classification model on a cropped goat image. Returns label or None."""
    if model is None or crop.size == 0:
        return None
    result = model(crop, verbose=False)[0]
    if float(result.probs.top1conf) < CLASSIFY_MIN_CONF:
        return None
    return result.names[int(result.probs.top1)]


def best_vote(counter):
    """Most common label seen for one goat (voting over many frames = more reliable)."""
    return counter.most_common(1)[0][0] if counter else "?"


def build_report(current_count, seen_frames, breed_votes, gender_votes):
    confirmed = [t for t, n in seen_frames.items() if n >= MIN_TRACK_FRAMES]
    lines = [
        "Goat report",
        f"Visible now: {current_count}",
        f"Total counted so far: {len(confirmed)}",
    ]
    if BREED_MODEL_PATH:
        breeds = Counter(best_vote(breed_votes[t]) for t in confirmed)
        lines.append("Breeds: " + (", ".join(f"{k}: {v}" for k, v in breeds.items()) or "-"))
    if GENDER_MODEL_PATH:
        genders = Counter(best_vote(gender_votes[t]) for t in confirmed)
        lines.append("Gender: " + (", ".join(f"{k}: {v}" for k, v in genders.items()) or "-"))
    return "\n".join(lines)


def main():
    detector = YOLO(DETECTOR_PATH)
    breed_model = YOLO(BREED_MODEL_PATH) if BREED_MODEL_PATH else None
    gender_model = YOLO(GENDER_MODEL_PATH) if GENDER_MODEL_PATH else None

    target_ids = [i for i, name in detector.names.items() if name in TARGET_NAMES]
    if not target_ids:
        print("Detector has none of these classes:", TARGET_NAMES)
        print("Available classes:", list(detector.names.values()))
        return

    camera = cv2.VideoCapture(SOURCE)
    if not camera.isOpened():
        print("Cannot open video source:", SOURCE)
        return

    seen_frames = defaultdict(int)          # track id -> frames seen
    breed_votes = defaultdict(Counter)      # track id -> breed votes
    gender_votes = defaultdict(Counter)     # track id -> gender votes

    last_report = time.time()
    last_alert = 0
    below_since = None
    current_count = 0
    frame = None

    print("Goat monitor started. Press 'q' to quit.")

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Video ended or camera failed.")
            break

        result = detector.track(
            frame, persist=True, conf=CONF, classes=target_ids,
            tracker="bytetrack.yaml", verbose=False,
        )[0]

        boxes = result.boxes
        current_count = len(boxes)

        if boxes.id is not None:
            for box, track_id in zip(boxes.xyxy, boxes.id):
                tid = int(track_id)
                x1, y1, x2, y2 = map(int, box)
                seen_frames[tid] += 1

                # Classify now and then, and vote over time
                if seen_frames[tid] % CLASSIFY_EVERY == 1:
                    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                    breed = classify(breed_model, crop)
                    gender = classify(gender_model, crop)
                    if breed:
                        breed_votes[tid][breed] += 1
                    if gender:
                        gender_votes[tid][gender] += 1

                label = f"ID{tid}"
                if breed_model:
                    label += f" {best_vote(breed_votes[tid])}"
                if gender_model:
                    label += f" {best_vote(gender_votes[tid])}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        now = time.time()

        # Alert if fewer goats than expected are visible for a while
        if EXPECTED_COUNT is not None:
            if current_count < EXPECTED_COUNT:
                below_since = below_since or now
                if (now - below_since > MISSING_AFTER_SECONDS
                        and now - last_alert > ALERT_COOLDOWN):
                    last_alert = now
                    send_telegram(
                        f"ALERT: only {current_count} of {EXPECTED_COUNT} goats visible.",
                        frame.copy(),
                    )
            else:
                below_since = None

        # Periodic report
        if now - last_report > REPORT_EVERY_SECONDS:
            last_report = now
            send_telegram(
                build_report(current_count, seen_frames, breed_votes, gender_votes),
                frame.copy(),
            )

        cv2.putText(frame, f"Goats visible: {current_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Goat Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
    print(build_report(current_count, seen_frames, breed_votes, gender_votes))


if __name__ == "__main__":
    main()
