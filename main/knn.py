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

This program performs the ASL detection using the kNN algorithm.

'''


import csv
import math
from collections import Counter


def euclidean_distance(pointX, pointY):
    total = 0

    for a, b in zip(pointX, pointY):
        total += (a - b) ** 2
    return math.sqrt(total)

def load_dataset():
    features = []
    labels = []

    with open("data/processed/landmarks_cleaned.csv", "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            coordinates = []

            for i in range(21):
                coordinates.append(float(row[f"x{i}"]))
                coordinates.append(float(row[f"y{i}"]))
                coordinates.append(float(row[f"z{i}"]))

            # skip images where no hand was detected
            if all(value == 0 for value in coordinates):
                continue

            features.append(coordinates)
            labels.append(row["label"])

    return features, labels

def get_neighbours(data, labels, test_point, k):
    distances = []

    for point, label in zip(data, labels):
        distance = euclidean_distance(point, test_point)
        distances.append((distance, label))

    distances.sort(key=lambda item: item[0])
    return distances[:k]

def knn_prediction(data, labels, test_point, k):
    neighbours = get_neighbours(data, labels, test_point, k)
    neighbours_lables = []

    for distance, label in neighbours:
        neighbours_lables.append(label)

    most_common_label = Counter(neighbours_lables)

    return most_common_label.most_common(1)[0][0]

def main():
    data, labels = load_dataset()

    test = data[1]
    k = 5

    prediction = knn_prediction(data, labels, test, k)

    print("Actual letter:", labels[1])
    print("prediction:", prediction)
