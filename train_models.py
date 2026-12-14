"""
Train your own goat models. Run one step at a time:

    python train_models.py detector
    python train_models.py breed
    python train_models.py gender

After training, copy the path of best.pt into goat_monitor.py
(DETECTOR_PATH, BREED_MODEL_PATH, GENDER_MODEL_PATH).

-------- DATASET LAYOUT --------

1) DETECTOR (finds goats in a picture). Label images with boxes using Roboflow
   (roboflow.com) with a single class "goat", then export in "YOLOv8" format:
       goat_data/data.yaml
       goat_data/train/images, goat_data/train/labels
       goat_data/valid/images, goat_data/valid/labels

2) BREED CLASSIFIER (one folder per breed, photos of ONE goat each, cropped):
       breed_data/train/Boer/*.jpg
       breed_data/train/Sirohi/*.jpg
       breed_data/train/Black_Bengal/*.jpg
       breed_data/val/Boer/*.jpg  ... (same folder names)

3) GENDER CLASSIFIER (same idea):
       gender_data/train/male/*.jpg
       gender_data/train/female/*.jpg
       gender_data/val/male/*.jpg
       gender_data/val/female/*.jpg

Aim for 200+ images per class, taken in real sheds, different angles and light.
"""

import sys

from ultralytics import YOLO


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    step = sys.argv[1]

    if step == "detector":
        YOLO("yolov8n.pt").train(data="goat_data/data.yaml", epochs=50, imgsz=640)
    elif step == "breed":
        YOLO("yolov8n-cls.pt").train(data="breed_data", epochs=30, imgsz=224, name="breed")
    elif step == "gender":
        YOLO("yolov8n-cls.pt").train(data="gender_data", epochs=30, imgsz=224, name="gender")
    else:
        print("Unknown step. Use: detector, breed or gender")


if __name__ == "__main__":
    main()
