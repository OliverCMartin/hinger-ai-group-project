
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

This file contains the Random Forest classifier.
A Random Forest uses multiple Decision Trees to make
a prediction rather than relying on just one tree.
Each tree makes its own prediction, and the final
prediction is decided by a majority vote.
The outcome is decided by the majority vote between trees,
imporving the overfitting problem that Decision Trees
have.
This was used alongside the Decision Tree classifier
because it would make a good comparison.

'''

from sklearn.ensemble import RandomForestClassifier


def train_classifier(X_train, y_train, **parameters):
    # Default settings for the Random Forest
    parameters.setdefault("n_estimators", 100) # Best estimators for the tested dataset was 150.
    parameters.setdefault("random_state", 1) # Random state makes the results reproducible when testing

    model = RandomForestClassifier(**parameters)
    model.fit(X_train, y_train)

    return model

#The prediction function uses the training data to predict the ASL characters in the test data.
def predict(model, X_test):

    predictions = model.predict(X_test)

    return predictions

#Just to test that everything runs. This program is handled elsewhere.
if __name__ == "__main__":
    print("Random Forest classifier working")
