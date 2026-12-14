

"""
Turn a video into still images for labeling/training.

Usage:
    python extract_frames.py shed_video.mp4          # 1 image every 1 second
    python extract_frames.py shed_video.mp4 0.5      # 1 image every 0.5 seconds

Images are saved into the folder "frames".
"""

import os
import sys

import cv2


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    video_path = sys.argv[1]
    every_seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

    os.makedirs("frames", exist_ok=True)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        print("Cannot open video:", video_path)
        return

    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    step = max(int(fps * every_seconds), 1)
    base = os.path.splitext(os.path.basename(video_path))[0]

    frame_number = 0
    saved = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_number % step == 0:
            cv2.imwrite(f"frames/{base}_{saved:05d}.jpg", frame)
            saved += 1
        frame_number += 1

    capture.release()
    print(f"Saved {saved} images into the 'frames' folder.")


if __name__ == "__main__":
    main()
