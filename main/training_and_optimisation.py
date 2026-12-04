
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

This file is used to train and test the different classifiers
for recognising the ASL hand gestures.

The three classifiers being used are:
- k-NN
- Decision Tree
- Random Forest

The program will first load the cleaned training data.
It then tests the default settings for each classifier,
before trying different settings using 5-fold cross validation.

Once the best settings have been found, the models are
trained again using all of the training data.

Finally, they are tested using a separate dataset from
a person who was not included in the training data.

The results are then compared to see which classifier
works best for recognising the different letters.

'''

import csv
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


# use the functions from our own k-NN file
from knn import get_neighbours


# file locations
PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAINING_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks_cleaned.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test_landmarks.csv"

MODEL_PATH = PROJECT_ROOT / "models"
RESULTS_PATH = PROJECT_ROOT / "results"

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# keep the same random state so the results can be repeated
RANDOM_STATE = 1

# kNN classifier
# Still using the custom kNN implementation. But with the Sklearn moddler added on top.

class KNNModel(ClassifierMixin, BaseEstimator):

    def __init__(self, k=5, weights="uniform"):
        self.k = k
        self.weights = weights

    def fit(self, X, y):

        # just store the training data for later
        self.X_train = list(X)
        self.y_train = list(y)
        self.classes_ = np.unique(y)

        return self

    def predict(self, X):

        predictions = []

        for test_point in X:

            # get the closest neighbours using our kNN import
            neighbours = get_neighbours(self.X_train, self.y_train, test_point, self.k)

            votes = {}

            # checking if any neighbours have exactly the same coordinates. If they do then we will use them because they are more reliable
            zero_distance = [label for distance, label in neighbours if distance == 0]

            for distance, label in neighbours:

                if label not in votes:
                    votes[label] = 0

                if self.weights == "uniform":
                    votes[label] += 1

                elif self.weights == "distance":

                    if zero_distance:

                        if distance == 0:
                            votes[label] += 1

                    else:
                        votes[label] += 1 / distance

            # choose the letter with the most votes
            prediction = max(votes, key=votes.get)
            predictions.append(prediction)

        return np.array(predictions)

# loading the data
def load_dataset(file_path):

    features = []
    labels = []

    if not file_path.exists():
        raise FileNotFoundError(
            f"\nCould not find {file_path}\n"
            "Check that the dataset has been created first.")

    #Copied straight out of the kNN file.
    with open(file_path, "r", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            coordinates = []

            # each hand has 21 landmarks, with x, y and z for each one
            for i in range(21):

                coordinates.append(float(row[f"x{i}"]))
                coordinates.append(float(row[f"y{i}"]))
                coordinates.append(float(row[f"z{i}"]))

            # ignore failed detections and invalid values
            if all(value == 0 for value in coordinates):
                continue

            if not np.isfinite(coordinates).all():
                continue

            features.append(coordinates)
            labels.append(row["label"])

    return np.array(features), np.array(labels)


def load_data():

    print("\nLoading datasets")

    X_train, y_train = load_dataset(TRAINING_PATH)
    X_test, y_test = load_dataset(TEST_PATH)

    print("\nTraining images:", len(X_train))
    print("Test images:", len(X_test))
    print("Number of features:", X_train.shape[1])

    # make sure the datasets have the same features
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Training and test features do not match.")

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("One of the datasets is empty.")

    # check that the test data contains the same letters
    if set(y_train) != set(y_test):
        raise ValueError("Training and test datasets do not contain the same letters.")

    return X_train, y_train, X_test, y_test


# class distribution
def plot_class_distribution(y_train, y_test):

    training_counts = Counter(y_train)
    test_counts = Counter(y_test)

    training_values = [ training_counts.get(letter, 0) for letter in LETTERS]

    test_values = [test_counts.get(letter, 0) for letter in LETTERS]

    positions = np.arange(len(LETTERS))
    width = 0.4

    plt.figure(figsize=(14, 6))

    #This is vertially the same bar chart code as in data_analysis.
    plt.bar(positions - width / 2, training_values, width, label="Training data")

    plt.bar(positions + width / 2, test_values, width, label="Test data")

    plt.xticks(positions, LETTERS)
    plt.xlabel("ASL Letter")
    plt.ylabel("Number of Images")
    plt.title("Training and Test Data Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_PATH / "class_distribution.png")
    plt.show()

# evaluating the models
# use the same measurements for all three models for fair comparisons

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions, average="macro", zero_division=0)

    recall = recall_score(y_test, predictions, average="macro", zero_division=0)

    f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "predictions": predictions}


def print_metrics(name, metrics):

    print("\n", name, "results:")
    print("Accuracy: ", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:   ", round(metrics["recall"], 4))
    print("F1-score: ", round(metrics["f1"], 4))



# training and optimising

def train_and_optimise(X_train, y_train):

    # split the training data into 5 folds (as specified in the briefing)
    # stratified keeps the letters fairly balanced in each fold
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # the scores we want to collect
    scoring = {"accuracy": "accuracy", "precision": "precision_macro", "recall": "recall_macro", "f1": "f1_macro"}

    # set up the classifiers and the settings we want to try.
    # 2 hyperparameters as per specification.
    classifiers = {
        "k-NN": {
            "model": KNNModel(),
            "parameters": {
                "k": [1, 3, 5, 7, 9, 11, 13],
                "weights": ["uniform", "distance"]
            }
        },

        "Decision Tree": {
            "model": DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ),
            "parameters": {
                "max_depth": [None, 5, 10, 20, 30],
                "min_samples_split": [2, 5, 10, 15]
            }
        },

        "Random Forest": {
            "model": RandomForestClassifier(
                random_state=RANDOM_STATE
            ),
            "parameters": {
                "n_estimators": [50, 100, 150],
                "max_depth": [None, 10, 20]
            }
        }
    }

    best_models = {}
    results = {}

    # train each classifier one at a time
    for name, details in classifiers.items():


        print("\n" + "Training", name)

        model = details["model"]

        # first the model with its default settings
        baseline = cross_validate(model, X_train, y_train, cv=cross_validation, scoring=scoring, n_jobs=-1)

        print("\nDefault settings:")
        print("Accuracy:", round(baseline["test_accuracy"].mean(), 4))
        print("Precision:", round(baseline["test_precision"].mean(), 4))
        print("Recall:", round(baseline["test_recall"].mean(), 4))
        print("F1-score:", round(baseline["test_f1"].mean(), 4))

        # the different parameter combinations
        # GridSearchCV runs each combination using 5-fold CV
        search = GridSearchCV(model, details["parameters"], scoring=scoring, refit="f1", cv=cross_validation, n_jobs=-1, verbose=1)

        search.fit(X_train, y_train)

        print("\nBest settings:")
        print(search.best_params_)

        print("Best CV F1-score:",round(search.best_score_, 4))

        # keep the best version of this model
        best_models[name] = search.best_estimator_

        # save the baseline and optimised results
        results[name] = {
            "baseline_accuracy": baseline["test_accuracy"].mean(),
            "baseline_precision": baseline["test_precision"].mean(),
            "baseline_recall": baseline["test_recall"].mean(),
            "baseline_f1": baseline["test_f1"].mean(),

            "best_accuracy": search.cv_results_[
                "mean_test_accuracy"
            ][search.best_index_],

            "best_precision": search.cv_results_[
                "mean_test_precision"
            ][search.best_index_],

            "best_recall": search.cv_results_[
                "mean_test_recall"
            ][search.best_index_],

            "best_f1": search.best_score_,
            "best_parameters": search.best_params_
        }

    return best_models, results

# comparing the cross validation results

def plot_cv_results(results):

    names = list(results.keys())

    baseline_scores = [results[name]["baseline_f1"] for name in names]

    best_scores = [results[name]["best_f1"] for name in names]

    positions = np.arange(len(names))
    width = 0.35

    plt.figure(figsize=(9, 6))

    plt.bar(positions - width / 2, baseline_scores, width, label="Default settings")

    plt.bar(positions + width / 2, best_scores, width, label="Optimised settings")

    plt.xticks(positions, names)
    plt.ylim(0, 1)
    plt.ylabel("Macro F1-score")
    plt.title("Default vs Optimised Models")
    plt.legend()
    plt.tight_layout()

    plt.savefig(RESULTS_PATH / "cross_validation_comparison.png")
    plt.show()

# saving the models

def save_models(best_models):

    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    for name, model in best_models.items():

        # make the classifier namen for a filename
        filename = name.lower().replace(" ", "_") + ".joblib"

        joblib.dump(model, MODEL_PATH / filename)
        print("Saved", name, "to models/" + filename)

# testing with the independent test data

def test_models(best_models, X_test, y_test):

    test_results = {}

    for name, model in best_models.items():

        print("Testing", name)

        # this data has not been loaded into the model dataset so it is a fresh data to compare and test with
        metrics = evaluate_model(model, X_test, y_test)

        print_metrics(name, metrics)

        print("\nClassification report:")

        print(classification_report(y_test, metrics["predictions"], labels=LETTERS, zero_division=0))

        test_results[name] = metrics

    return test_results

# graphs for the final results

def plot_test_results(test_results):

    names = list(test_results.keys())

    accuracy = [test_results[name]["accuracy"] for name in names]

    precision = [test_results[name]["precision"] for name in names]

    recall = [test_results[name]["recall"] for name in names]

    f1 = [test_results[name]["f1"] for name in names]

    positions = np.arange(len(names))
    width = 0.2

    plt.figure(figsize=(10, 6))

    plt.bar(positions - 1.5 * width, accuracy, width, label="Accuracy")
    plt.bar(positions - 0.5 * width, precision, width, label="Precision")
    plt.bar(positions + 0.5 * width, recall, width, label="Recall")
    plt.bar(positions + 1.5 * width, f1, width, label="F1-score")
    plt.xticks(positions, names)
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Independent Test Results")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_PATH / "test_performance.png")
    plt.show()

def plot_confusion_matrix(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    matrix = confusion_matrix(y_test,predictions,labels=LETTERS)

    display = ConfusionMatrixDisplay(confusion_matrix=matrix,display_labels=LETTERS)

    #fig not currenly used but is needed for the display.plot stuff and is good for testing.
    fig, ax = plt.subplots(figsize=(13, 13))

    display.plot(ax=ax, xticks_rotation="vertical",cmap="Blues", colorbar=False)

    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()
    filename = name.lower().replace(" ", "_")
    plt.savefig(RESULTS_PATH / (filename + "_confusion_matrix.png"))
    plt.show()

# main program

def main():

    print("\nHinger - Training and Optimisation")

    # making sure these folders exist
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    # load the two datasets
    X_train, y_train, X_test, y_test = load_data()

    # show how many examples we have for each letter
    plot_class_distribution(y_train, y_test)
    # train the models and find their best settings
    best_models, cv_results = train_and_optimise(X_train,y_train)
    # comparing default and optimised CV results
    plot_cv_results(cv_results)
    # saving all three trained models
    save_models(best_models)
    # now test them using the separate test dataset
    test_results = test_models(best_models, X_test,y_test)
    # compare the final results
    plot_test_results(test_results)
    # make a confusion matrix for each model
    for name, model in best_models.items():
        plot_confusion_matrix(name, model, X_test, y_test)

    # choose the best model using its cross validation F1-score
    # don't use the test results to choose the model
    best_name = max(cv_results, key=lambda name: cv_results[name]["best_f1"])

    best_model = best_models[best_name]

    print("BEST OVERALL CLASSIFIER")

    print("Classifier:", best_name)
    print("Best settings:", cv_results[best_name]["best_parameters"])

    print("CV F1-score:", round(cv_results[best_name]["best_f1"], 4))

    print("Test F1-score:",round(test_results[best_name]["f1"], 4))

    # save another copy of the best model
    # this is the one we can load into a3_advGame.py later
    #so hopefully we can in future load the best model so that the game can be more accurate.
    joblib.dump(best_model, MODEL_PATH / "best_classifier.joblib")

    print("\nBest model saved as models/best_classifier.joblib")
    print("\nFinished")


main()
