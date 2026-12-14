# Goat Monitor: count goats, predict breed and gender, alert the farmer's phone

Language: **Python**. Libraries: **YOLOv8 (ultralytics)**, **OpenCV**, **requests**.

## Files

| File | Purpose |
|---|---|
| `goat_monitor.py` | The main program: detect, track, count, classify, send phone alerts |
| `extract_frames.py` | Turn shed videos into images |
| `prepare_dataset.py` | Crop goats from images and split sorted data into train/val |
| `train_models.py` | Train the detector, breed model and gender model |
| `requirements.txt` | Libraries to install |

---

## PART A: One-time setup

1. Install **Python 3.10 or newer** from python.org (tick "Add Python to PATH").
2. Install **VS Code** and its **Python** extension.
3. Create a folder `goat_project` and put all the files above inside it.
4. In VS Code: File > Open Folder > `goat_project`.
5. Open the terminal (Ctrl + `) and create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate          (Windows)
   source venv/bin/activate       (Mac/Linux)
   ```
6. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
7. **Telegram bot** (for phone alerts):
   - In Telegram, open **@BotFather**, send `/newbot`, and copy the **token**.
   - Send "hi" to your new bot.
   - Open `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser and copy the number after `"chat":{"id":`.
   - Paste both into `BOT_TOKEN` and `CHAT_ID` inside `goat_monitor.py`.

## PART B: Quick test (works without training)

1. Download any short video of goats (or sheep) and save it as `test.mp4` in the project folder.
2. In `goat_monitor.py` set `SOURCE = "test.mp4"`.
3. Run `python goat_monitor.py`. You should see boxes with IDs and a "Goats visible" count.
4. Press `q` to quit. The final count prints in the terminal.

This uses the general YOLO model, where "sheep" stands in for goat. Counting will be okay, but breed and gender are not predicted yet.

## PART C: Train your own goat detector (better counting)

1. **Record videos** in the farmer's shed: different times of day, different angles, 5 to 10 minutes each.
2. **Extract images:**
   ```
   python extract_frames.py shed_video.mp4 1
   ```
   Use images from the `frames` folder.
3. **Label them** on roboflow.com (free): create a project, upload the images, draw a box around every goat with the class name `goat`. Aim for 300 or more images.
4. In Roboflow, click Generate > Export > format **YOLOv8** > download the zip. Unzip it into the project and rename the folder to `goat_data`. It must contain `data.yaml`.
5. **Train.** A laptop CPU is slow, so use a free GPU on **Google Colab** if you can. In the terminal:
   ```
   python train_models.py detector
   ```
6. When it finishes, the model is at `runs/detect/train/weights/best.pt` (the number after `train` may change). Set this in `goat_monitor.py`:
   ```
   DETECTOR_PATH = "runs/detect/train/weights/best.pt"
   ```

## PART D: Breed and gender prediction

1. Cut goats out of your images:
   ```
   python prepare_dataset.py crops frames runs/detect/train/weights/best.pt
   ```
2. In File Explorer, **sort the crops by hand** into folders:
   ```
   breed_sorted/Boer/        breed_sorted/Sirohi/        breed_sorted/Black_Bengal/
   gender_sorted/male/       gender_sorted/female/
   ```
   Ask the farmer to tell you each goat's breed and gender, because you cannot reliably label them by guessing. Aim for **200 or more images per class**.
3. Split into train and validation:
   ```
   python prepare_dataset.py split breed_sorted breed_data
   python prepare_dataset.py split gender_sorted gender_data
   ```
4. Train both models:
   ```
   python train_models.py breed
   python train_models.py gender
   ```
5. Plug them in inside `goat_monitor.py`:
   ```
   BREED_MODEL_PATH  = "runs/classify/breed/weights/best.pt"
   GENDER_MODEL_PATH = "runs/classify/gender/weights/best.pt"
   ```
6. Run `python goat_monitor.py`. Labels now look like `ID3 Boer female`.

Check the accuracy shown at the end of training. If it is below about 80%, collect more and better photos before showing it to a customer.

## PART E: Deploy at the farm

1. Mount a camera high up, looking down at the shed or at the gate goats walk through. Use a webcam, or an IP/CCTV camera. For CCTV set `SOURCE = "rtsp://user:password@camera_ip:554/stream"`.
2. Set `EXPECTED_COUNT` to the number of goats the farmer owns, to get a "goat missing" alert.
3. Keep a laptop or mini PC connected to the camera and the internet, and run `python goat_monitor.py`.
4. The farmer receives a photo and summary every 10 minutes (change `REPORT_EVERY_SECONDS`).

## Troubleshooting

- **Cannot open video source**: for a webcam try `SOURCE = 1`; for a file check the filename and folder.
- **Count is too high**: raise `MIN_TRACK_FRAMES` or `CONF`.
- **Goats are missed**: lower `CONF`, or add more labeled images and retrain.
- **Telegram says "chat not found"**: send a message to your bot first, then re-check `CHAT_ID`.
- **Slow video**: use a smaller model (`yolov8n`), close other programs, or run on a GPU.
- **Never share your bot token**, and don't upload the file to GitHub with it filled in.
