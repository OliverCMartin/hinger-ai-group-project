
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

This is to analyse the feature importance of the hand landmarks, to say
what coordinates are the most useful for recognising the ASL letters.
'''


import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_COLUMNS = [f"{axis}{i}" for i in range(21) for axis in ["x", "y", "z"]]

IMPORTANCE_PATH = PROJECT_ROOT / "data" / "processed" / "feature_importance" / "feature_importance.csv"

# 40 most important features
NUMBER_OF_FEATURES = 40


def get_selected_features():
    features = []

    with open(IMPORTANCE_PATH, "r", newline="") as file:
        reader = csv.DictReader(file)

        results = list(reader)

    # Sort features from most important to least important
    results.sort(key=lambda row: float(row["Importance"]), reverse=True)

    # Keep only the top 40
    for row in results[:NUMBER_OF_FEATURES]:
        features.append(row["Feature"])
    return features


def select_features(data, selected_features):
    # Find the positions of the features we want to keep
    feature_indexes = [
        i for i, feature in enumerate(FEATURE_COLUMNS)
        if feature in selected_features
    ]

    # Remove the features we don't need
    selected_data = [
        [row[i] for i in feature_indexes]
        for row in data
    ]

    return selected_data
