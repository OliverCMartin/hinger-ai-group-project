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

This files creates a new landmarks dataset. It cleans the original dataset by:
1. Removing invalid rows and failed media pipe detections.
2. Removing all duplicate rows.

note: attempted to normalise the landmarks to the wrist coordinate but this broke the
detection algorithm so it was removed, this could be due to how the images are taken
and croped before they are saved.
'''
import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks_cleaned.csv"


def load_dataset():
    rows = []

    with open(INPUT_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            rows.append(row)

    return rows


def clean_dataset(rows):
    cleaned_rows = []
    seen = set()

    for row in rows:

        try:
            features = [
                float(row[f"{axis}{i}"])
                for i in range(21)
                for axis in ["x", "y", "z"]
            ]
        except (ValueError, TypeError, KeyError):
            continue

        # Remove invalid values
        if not all(math.isfinite(value) for value in features):
            continue

        # Remove failed detections
        if all(value == 0 for value in features):
            continue

        # Remove duplicate landmark data
        feature_tuple = tuple(features)

        if feature_tuple in seen:
            continue

        seen.add(feature_tuple)
        cleaned_rows.append(row)

    return cleaned_rows


def save_dataset(rows):
    headers = [
        f"{axis}{i}"
        for i in range(21)
        for axis in ["x", "y", "z"]
    ]
    headers.append("label")

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = load_dataset()

    print("Original rows:", len(rows))

    cleaned_rows = clean_dataset(rows)

    print("Cleaned rows:", len(cleaned_rows))
    print("Removed rows:", len(rows) - len(cleaned_rows))

    save_dataset(cleaned_rows)

    print("Cleaned dataset saved!")


main()
