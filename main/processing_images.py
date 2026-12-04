'''

Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

- Group -

Group: A03

- Authors -

100511209
100515773
100485591
100515689

- Overview -

This program convert the images into landmarks saved to a labelled CSV file.

'''


import csv
from pathlib import Path

import cv2
from hand_tracking import HandTracker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
IMAGE_PATH = PROJECT_ROOT / "data" / "images" #Change to test_images, when collecting test data
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks.csv" #Change to test_landmarks.csv, when collecting test data
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def main():
    if not IMAGE_PATH.exists():
        print("image directory not found")
        return

    image_files = []

    for letter in LETTERS:
        letterFolder = IMAGE_PATH / letter

        for image_path in sorted(letterFolder.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_files.append((image_path, letter))

    if not image_files:
        print("No image found")
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    #Creating CSV heeadings.

    columns = []

    for i in range(21):

        columns.extend([f"x{i}", f"y{i}", f"z{i}"])

    columns.append("label")

    tracker = HandTracker()

    try:
        with open(OUTPUT_PATH, "w", newline="") as file:

            writer = csv.writer(file)
            writer.writerow(columns)

            for index, (image_path, letter) in enumerate(image_files, start=1):
                print(f"[{index}/{len(image_files)}] " f"Processing {image_path.name}")

                #loading a saved image.
                frame = cv2.imread(str(image_path))
                if frame is None:
                    print("  Could not read image.")
                    continue

                #getting the 63 landmark coordinates
                landmarks = tracker.process_frame(frame)

                #use zeros when MediaPipe finds no hand
                if landmarks is None:
                    landmarks = [0.0] * 63
                    print("  No hand detected")
                writer.writerow(landmarks + [letter])

    finally:
        tracker.close()

    print("\nProcessing finished")

if __name__ == "__main__":
    main()
