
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

THIS WAS MADE TO FIX AN ISSUE
its a rough fix, but it was made because getting the top 40 features to work
withing camera.py was not working because it keep looking in the wrong location because
of how it wanted to save the class in the original file training and op but this seems
to fix the issue. 
'''

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
import numpy as np


class FeatureSelector(BaseEstimator, TransformerMixin):

    def __init__(self, number_of_features=40):
        self.number_of_features = number_of_features

    def fit(self, X, y):

        # Train a Random Forest to calculate feature importance
        model = RandomForestClassifier(n_estimators=200,random_state=1)

        model.fit(X, y)

        importance_scores = model.feature_importances_

        #this was changed to allow for the addition of sorting the most important
        #landmarks in the data_analysis graphs.
        # Save the importance scores so they can be used for analysis
        self.feature_importances_ = importance_scores

        # Keep the most important features
        self.selected_indexes_ = np.argsort(importance_scores)[-self.number_of_features:]

        return self

    def transform(self, X):

        # Convert the input into a NumPy array
        X = np.asarray(X)

        # Keep only the selected features
        return X[:, self.selected_indexes_]