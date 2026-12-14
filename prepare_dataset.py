"""
Dataset helper for the breed and gender classifiers.

STEP 1: cut every goat out of your images
    python prepare_dataset.py crops frames
    -> saves small goat pictures into "crops_unsorted"
    (uses yolov8n.pt by default; pass your own detector as a 3rd argument:
     python prepare_dataset.py crops frames runs/detect/train/weights/best.pt)

STEP 2: sort the pictures BY HAND into folders named after the label, e.g.
    breed_sorted/Boer/       breed_sorted/Sirohi/       breed_sorted/Black_Bengal/
    gender_sorted/male/      gender_sorted/female/
    (just drag and drop files in File Explorer)

STEP 3: split each sorted folder into train (80%) and val (20%)
    python prepare_dataset.py split breed_sorted breed_data
    python prepare_dataset.py split gender_sorted gender_data
"""

import os
import random
import shutil
import sys

import cv2
from ultralytics import YOLO

IMAGE_TYPES = (".jpg", ".jpeg", ".png")
TARGET_NAMES = {"goat", "sheep"}


def make_crops(images_folder, detector_path="yolov8n.pt"):
    detector = YOLO(detector_path)
    target_ids = [i for i, n in detector.names.items() if n in TARGET_NAMES]
    os.makedirs("crops_unsorted", exist_ok=True)

    saved = 0
    for name in sorted(os.listdir(images_folder)):
        if not name.lower().endswith(IMAGE_TYPES):
            continue
        image = cv2.imread(os.path.join(images_folder, name))
        if image is None:
            continue
        result = detector(image, conf=0.4, classes=target_ids, verbose=False)[0]
        for index, box in enumerate(result.boxes.xyxy):
            x1, y1, x2, y2 = map(int, box)
            crop = image[max(y1, 0):y2, max(x1, 0):x2]
            if crop.size == 0:
                continue
            out_name = f"{os.path.splitext(name)[0]}_{index}.jpg"
            cv2.imwrite(os.path.join("crops_unsorted", out_name), crop)
            saved += 1
    print(f"Saved {saved} goat crops into 'crops_unsorted'. Now sort them into folders by hand.")


def split_dataset(source, destination, val_fraction=0.2):
    random.seed(42)
    for label in sorted(os.listdir(source)):
        label_folder = os.path.join(source, label)
        if not os.path.isdir(label_folder):
            continue
        files = [f for f in os.listdir(label_folder) if f.lower().endswith(IMAGE_TYPES)]
        random.shuffle(files)
        val_count = max(int(len(files) * val_fraction), 1)
        parts = {"val": files[:val_count], "train": files[val_count:]}
        for part, part_files in parts.items():
            out_folder = os.path.join(destination, part, label)
            os.makedirs(out_folder, exist_ok=True)
            for f in part_files:
                shutil.copy(os.path.join(label_folder, f), os.path.join(out_folder, f))
        print(f"{label}: {len(parts['train'])} train, {len(parts['val'])} val")
    print("Done. Dataset ready in:", destination)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    command = sys.argv[1]
    if command == "crops":
        detector_path = sys.argv[3] if len(sys.argv) > 3 else "yolov8n.pt"
        make_crops(sys.argv[2], detector_path)
    elif command == "split" and len(sys.argv) >= 4:
        split_dataset(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
