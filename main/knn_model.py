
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

THIS WAS MADE TO FIX AN ISSUE
its a rough fix, but it was made because getting the top 40 features to work
withing camera.py was not working because it keep looking in the wrong location because
of how it wanted to save the class in the original file training and op but this seems
to fix the issue. 
'''

from sklearn.base import BaseEstimator, ClassifierMixin

from knn import knn_prediction


class KNNModel(BaseEstimator, ClassifierMixin):

    def __init__(self, k=5, weights="uniform"):
        self.k = k
        self.weights = weights

    def fit(self, X, y):
        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = sorted(set(y))
        return self

    def predict(self, X):
        predictions = []

        for point in X:
            prediction = knn_prediction(self.X_train_, self.y_train_, point, self.k )

            predictions.append(prediction)

        return predictions