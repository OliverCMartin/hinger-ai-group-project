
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

This file contains the Decision Tree classifier.

A Decision Tree works by splitting the dataset into smaller
groups based on the values of the input features.

The algorithm learns which features are useful for separating
the different ASL letters.

This file contains the training and prediction functions.
The actual testing and optimisation will be done in
training_and_optimisation.py.
'''


from sklearn.tree import DecisionTreeClassifier


# This function trains the Decision Tree using the training data.
# We can also pass in different parameters when testing the
# algorithm, which will be useful later for hyperparameter tuning.
def train_classifier(X_train, y_train, **parameters):

    # Creating the Decision Tree.
    # random_state makes the results reproducible when testing.
    model = DecisionTreeClassifier(random_state=1, **parameters)

    # The model learns from the training features and their labels.
    model.fit(X_train, y_train)
    return model


# This function uses the trained Decision Tree to predict
# which ASL letters are represented by the test data.
def predict(model, X_test):

    predictions = model.predict(X_test)
    return predictions


# Small test to check that the file works on its own.
# The actual dataset and testing will be handled elsewhere.
if __name__ == "__main__":

    print("Decision Tree classifier is working")
