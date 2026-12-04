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

import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Use the cleaned dataset produced by data_preprocessing.py
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks_cleaned.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "feature_importance"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [f"{axis}{i}"for i in range(21) for axis in ["x", "y", "z"]]

def load_dataset():
    features = []
    labels = []

    with open(DATA_PATH, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                coordinates = [float(row[column]) for column in FEATURE_COLUMNS]
            except (ValueError, TypeError, KeyError):
                continue

            # Skip failed MediaPipe detections
            if all(value == 0 for value in coordinates):
                continue

            features.append(coordinates)
            labels.append(row["label"])

    return features, labels


def analyse_feature_importance(X_train, y_train):
    # Random Forest can estimate how useful each coordinate is
    model = RandomForestClassifier(n_estimators=200, random_state=1)

    model.fit(X_train, y_train)

    importance_scores = model.feature_importances_

    # Match each importance score to its coordinate name
    importance_results = list(zip(FEATURE_COLUMNS, importance_scores))

    # Put the most important features at the top
    importance_results.sort(key=lambda item: item[1], reverse=True)

    return importance_results


def save_importance_results(results):
    output_file = OUTPUT_PATH / "feature_importance.csv"

    with open(output_file, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["Feature", "Importance"])

        for feature, importance in results:
            writer.writerow([feature, importance])

    print("Feature importance results saved!")


def plot_feature_importance(results):
    # Only show the 20 most important coordinates
    top_features = results[:20]

    names = [item[0] for item in top_features]
    scores = [item[1] for item in top_features]

    plt.figure(figsize=(10, 7))

    plt.barh(names[::-1], scores[::-1])

    plt.xlabel("Feature Importance")
    plt.ylabel("Landmark Coordinate")
    plt.title("Top 20 Most Important Hand Landmark Features")

    plt.tight_layout()

    output_file = OUTPUT_PATH / "feature_importance.png"
    plt.savefig(output_file)
    plt.show()

def main():
    features, labels = load_dataset()

    print("Total usable samples:", len(features))

    # Split the data so feature importance is calculated using the training portion only
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=1, stratify=labels)

    print("Training samples:", len(X_train))

    results = analyse_feature_importance(X_train, y_train)

    print("\nTop 20 most important features:")

    for feature, importance in results[:20]:
        print(feature, ":", round(importance, 4))

    save_importance_results(results)
    plot_feature_importance(results)


main()
