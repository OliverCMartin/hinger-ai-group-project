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

This file examines and displays the distribution of images across the 
data images.

Records duplicates, failed detections, and invalid values, and calculates
statistics for each landmark.

Also generates charts to visualise distribution and help indentify
potential issues with the dataset and training.

'''
import csv
import math
import statistics
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt

# Initialising constants.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks_cleaned.csv" #Change to what csv file you want to be graphed.
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "analysis_cleaned"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FEATURE_COLUMNS = []
for i in range(21):
    FEATURE_COLUMNS.extend([f"x{i}", f"y{i}", f"z{i}"])


def load_dataset():
    rows = []

    # Loading the dataset from the CSV file and processing each row
    with open(DATA_PATH, "r", newline="") as file:
        reader = csv.DictReader(file)

        # Processing each row in the CSV file
        for row in reader:
            features = []
            valid = True


            for column in FEATURE_COLUMNS:
                # Making sure the column exists and it has a valid value
                if column in row and row[column]:
                    value = float(row[column])

                    # Making sure the value is finite
                    if not math.isfinite(value):
                        valid = False

                    features.append(value)

                else:
                    valid = False
            # Appending the new row to the list of rows to be added to the dataset

            rows.append({
                "features": features,
                "label": row.get("label", "").strip(),
                "valid": valid
            })
    return rows

#This function counts the number of usable images taken in the data folder for each letter.
def analyse_class_distribution(rows):

    class_counts = Counter()
    usable_counts = Counter()

    for row in rows:

        label = row["label"]

        if label in LETTERS:
            class_counts[label] += 1

            print("testing row", row) #TESTING

            # Counting all valid rows that have at least one usable feature.
            if row["valid"] and not all(value == 0 for value in row["features"]):
                usable_counts[label] += 1

    print("\n----CLASS DISTRIBUTION-----")

    for letter in LETTERS:
        print(f"{letter}: {class_counts[letter]} images "
              f"({usable_counts[letter]} usable)")

    return usable_counts

#This function checks, failed detections, invalid rows, and dupblicates.
def check_data_quality(rows):

    failed_detections = 0
    invalid_rows = 0
    duplicates = 0

    # Using a set to track the unique feature vectors becuase it prevents duplicates to save having to track it individually.
    seen_features = set()

    for row in rows:

        features = row["features"]

        if not row["valid"]:
            invalid_rows += 1
            continue

        if all(value == 0 for value in features):
            failed_detections += 1
            continue

        feature_tuple = tuple(features)

        if feature_tuple in seen_features:
            duplicates += 1
        else:
            seen_features.add(feature_tuple)

    print("\n-----DATA QUALITY------")
    print("Total images:", len(rows))
    print("Failed mediapipe detections:", failed_detections)
    print("Invalid rows:", invalid_rows)
    print("Duplicate feature vectors:", duplicates)
    print("Usable images:", len(rows) - failed_detections - invalid_rows - duplicates)

    return failed_detections, invalid_rows, duplicates

# This function calculates the minimum, maximum, mean, and standard deviation of the landmark data.
def analyse_feature_ranges(rows):

    feature_data = {column: [] for column in FEATURE_COLUMNS}

    for row in rows:

        if not row["valid"]:
            print("Testing row not valid")
            continue

        if all(value == 0 for value in row["features"]):
            print("Testing row has all 0s")
            continue

        # Appending the feature values to the corresponding lists in the feature data dictionary
        for column, value in zip(FEATURE_COLUMNS, row["features"]):
            feature_data[column].append(value)

    print("\n-----FEATURE STATISTICS------")

    for column, values in feature_data.items():

        if not values:
            print(column, "No valid data") #TESTING
            continue

        #Later used in the plotting of the boxplots.
        minimum = min(values)
        maximum = max(values)
        average = statistics.mean(values)
        std_dev = statistics.pstdev(values)

        print(f"{column}: "f"Min={minimum:.4f}, "f"Max={maximum:.4f}, "f"Mean={average:.4f}, "f"Std={std_dev:.4f}")

    return feature_data

# Plotting a bar chart to show the number of uable images.
def plot_class_distribution(class_counts):

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    letters = list(LETTERS)
    counts = [class_counts[letter] for letter in letters]

    # Creating a bar chart to visualize the number of usable images per ASL letter
    plt.figure(figsize=(12, 5))
    plt.bar(letters, counts)

    # Adding titles and labels to the chart
    plt.title("Number of Usable Images per ASL Letter")
    plt.xlabel("ASL Letter")
    plt.ylabel("Number of Images")

    plt.xticks(letters) # Setting the x-axis ticks to be the letters A-Z
    plt.tight_layout() # To make sure it all fits in the figure area and doesn't get cut off, like in testing

    plt.savefig(OUTPUT_PATH / "class_distribution.png")
    plt.show()

# This plots a boxplot showing standard diviations of all axis and coordinates of the images and landmarks.
def plot_feature_distributions(rows):

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    axis_data = {
        "x": [[] for _ in range(21)],
        "y": [[] for _ in range(21)],
        "z": [[] for _ in range(21)]}

    for row in rows:
        # Discarding invalid rows that were detected in mediapipe.
        if not row["valid"]:
            continue

        # Discarding the rows with all 0s
        if all(value == 0 for value in row["features"]):
            continue

        for i in range(21):
            axis_data["x"][i].append(row["features"][i * 3])
            axis_data["y"][i].append(row["features"][i * 3 + 1])
            axis_data["z"][i].append(row["features"][i * 3 + 2])

    # Creating 3 boxplots for each axis, they will each be savesd as a separate image file in the output directory
    for axis in ["x", "y", "z"]:

        plt.figure(figsize=(12, 5))

        plt.boxplot(axis_data[axis])

        # Adding titles and labels to the boxplot
        plt.title(f"Distribution of {axis.upper()} Coordinates")
        plt.xlabel("Landmark Number")
        plt.ylabel(f"{axis.upper()} Coordinate")

        plt.xticks(range(1, 22))
        plt.tight_layout()

        plt.savefig(OUTPUT_PATH / f"{axis}_coordinate_distribution.png")
        plt.show()


def main():

    if not DATA_PATH.exists():
        print("Dataset not found:", DATA_PATH)
        return

    rows = load_dataset()

    print("Total rows loaded:", len(rows))

    class_counts = analyse_class_distribution(rows)

    check_data_quality(rows)

    analyse_feature_ranges(rows)

    #Creating plots
    plot_class_distribution(class_counts)
    plot_feature_distributions(rows)

    print("\nAnalysis finished.")
    print("Charts saved to:", OUTPUT_PATH)

main()