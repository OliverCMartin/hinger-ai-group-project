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

#for making the top 40 data models
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Initialising constants.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_classifier.joblib" #for loading the top 40 landmarks
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks_cleaned.csv" #Change to what csv file you want to be graphed.
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "analysis" #analysis_40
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
                if row.get(column):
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

# Loading the 40 features selected by the best trained classifier.
def load_selected_features():

    model = joblib.load(MODEL_PATH)

    # Getting the feature selector from the saved pipeline
    selector = model.named_steps["feature_selection"]

    selected_indexes = selector.selected_indexes_

    # Converting the selected indexes into their original column names
    selected_columns = [FEATURE_COLUMNS[i] for i in selected_indexes]

    print("\n selected 40 ")

    for column in selected_columns:
        print(column)

    importance_scores = selector.feature_importances_

    return selected_indexes, selected_columns, importance_scores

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

    print("\n Class Distrobution ")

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
def analyse_feature_ranges(rows, selected_indexes= None):

    if selected_indexes is None:
        selected_indexes = range(63)

    selected_columns = [FEATURE_COLUMNS[i] for i in selected_indexes]

    feature_data = {column: [] for column in selected_columns}

    for row in rows:

        if not row["valid"]:
            print("Testing row not valid")
            continue

        if all(value == 0 for value in row["features"]):
            print("Testing row has all 0s")
            continue

        # Appending the feature values to the corresponding lists in the feature data dictionary
        for index in selected_indexes:
            column = FEATURE_COLUMNS[index]
            feature_data[column].append(row["features"][index])

    print("\n Feature stats")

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
def plot_feature_distributions(rows, selected_indexes, importance_scores):

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    if selected_indexes is None:
        selected_indexes = range(63)

    axis_data = {
        "x": [],
        "y": [],
        "z": []
    }

    for row in rows:

        # Discarding invalid rows and failed detections
        if not row["valid"]:
            continue

        if all(value == 0 for value in row["features"]):
            continue

        for index in selected_indexes:

            # Getting the original landmark number and coordinate axis
            column = FEATURE_COLUMNS[index]
            axis = column[0]

            axis_data[axis].append(row["features"][index])

        # Creating 3 boxplots for each axis
    for axis in ["x", "y", "z"]:
        # Getting the selected features for this axis, ordered by importance
        selected_axis_indexes = [
            i for i in selected_indexes
            if FEATURE_COLUMNS[i][0] == axis
        ]

        # Sorting features from most important to least important
        selected_axis_indexes.sort(key=lambda i: importance_scores[i], reverse=True)

        '''
        # CHANGE THE ABOVE TO ALLOW STANDARD GRAPH ANALYSIS WITHOUT THE TOP 40 SELECTION
        selected_axis_indexes.sort()
        '''
        selected_axis_columns = [FEATURE_COLUMNS[i] for i in selected_axis_indexes]

        # Getting the values for each selected feature
        axis_values = [
            [
                row["features"][i]
                for row in rows
                if row["valid"] and not all(v == 0 for v in row["features"])
            ]
            for i in selected_indexes
            if FEATURE_COLUMNS[i][0] == axis
        ]

        '''
        # CHANGE THE ABOVE TO ALLOW STANDARD GRAPH ANALYSIS WITHOUT THE TOP 40 SELECTION
        axis_values = [
            [
                row["features"][i]
                for row in rows
                if row["valid"] and not all(v == 0 for v in row["features"])
            ]
            for i in selected_axis_indexes
        ]
        '''

        plt.figure(figsize=(14, 6))

        plt.boxplot(axis_values)

        # Adding titles and labels to the boxplot
        plt.title(f"Selected {axis.upper()} Feature Distributions")
        plt.xlabel("Selected Features")
        plt.ylabel(f"{axis.upper()} Coordinate")

        # Showing the actual feature names along the bottom
        plt.xticks(
            range(1, len(selected_axis_columns) + 1),
            selected_axis_columns,
            rotation=90
        )

        plt.tight_layout()

        plt.savefig(OUTPUT_PATH / f"{axis}_coordinate_distribution.png")
        plt.show()


def main():

    if not DATA_PATH.exists():
        print("Dataset not found:", DATA_PATH)
        return

    if not MODEL_PATH.exists():
        print("Trained model not found:", MODEL_PATH)
        return

    rows = load_dataset()

    print("Total rows loaded:", len(rows))

    # Load the 40 features selected by the trained model
    selected_indexes, selected_columns, importance_scores = load_selected_features()

    # Analyse only the selected features
    analyse_feature_ranges(rows, selected_indexes)

    # Generate the three selected feature charts
    plot_feature_distributions(rows, selected_indexes, importance_scores)

    print("\nAnalysis finished.")
    print("Charts saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

'''
#THIS IS THE MAIN FUNCTION TO PRODUCE THE STANDARD ANALYSIS GRAPHS WITHOUT TOP 40 SELECTION
def main():

    if not DATA_PATH.exists():
        print("Dataset not found:", DATA_PATH)
        return

    rows = load_dataset()

    # Analysing the dataset
    class_counts = analyse_class_distribution(rows)
    check_data_quality(rows)
    analyse_feature_ranges(rows)

    # Generating the charts
    plot_class_distribution(class_counts)
    plot_feature_distributions(rows, None, None)

    print("\nAnalysis finished.")
    print("Charts saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
'''