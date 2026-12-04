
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

This is a test of the camera using python.
It purpose is to demonstrate the working camera,
and to use as a means of testing other aspects of the code.
For example, the program also demonstrates live landmark projection,
and live ASL gesture recognition.

This version also allows us to test different classifiers
using the same camera and hand detection system.
'''

import sys
import cv2

from collect_images import crop_hand
from hand_tracking import HandTracker
from knn import knn_prediction, load_dataset

# Import the other classifiers
from decision_tree import train_classifier as train_decision_tree
from decision_tree import predict as predict_decision_tree

from random_forest import train_classifier as train_random_forest
from random_forest import predict as predict_random_forest


def cam_main(classifier_name):

    # Load the landmark dataset
    data, labels = load_dataset()

    print("Dataset loaded:", len(data), "images")

    # Train the selected classifier before opening the camera
    if classifier_name == "decision_tree":

        model = train_decision_tree(data, labels)
        print("Decision Tree")

    elif classifier_name == "random_forest":

        model = train_random_forest(data, labels)
        print("Random Forest")

    else:
        model = None

    # Open the camera
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cam could not open")
        return

    tracker = HandTracker()

    print("Camera running using:", classifier_name)
    print("Press Q to quit.")

    previous_prediction = None

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            # Original copy of the camera frame
            original_frame = frame.copy()

            # Draw the landmarks on the hand
            display_frame = original_frame.copy()
            initial_landmarks = tracker.process_frame(display_frame)

            if initial_landmarks is not None:

                # Crop the hand
                cropped_image = crop_hand(original_frame, initial_landmarks)

                # Extract the landmarks from the cropped image
                landmarks = tracker.process_frame(cropped_image)

            else:
                landmarks = None

            # Mirror the video
            display_frame = cv2.flip(display_frame, 1)

            # Make a prediction using the selected classifier
            if landmarks is not None:

                if classifier_name == "knn":

                    prediction = knn_prediction(data, labels, landmarks, k=5)

                elif classifier_name == "decision_tree":

                    prediction = predict_decision_tree(model, [landmarks])[0]

                elif classifier_name == "random_forest":

                    prediction = predict_random_forest(model, [landmarks])[0]

                # Only print when the prediction changes
                if prediction != previous_prediction:
                    print("Predicted ASL letter:", prediction)
                    previous_prediction = prediction

            else:
                previous_prediction = None

            cv2.imshow("Hand Tracking", display_frame)

            # Q to quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":

    # Choose which classifier to use from the terminal
    if len(sys.argv) < 2:
        print("Classifier not active")
        print("python main/camera.py knn")
        print("python main/camera.py decision_tree")
        print("python main/camera.py random_forest")

    else:
        classifier_name = sys.argv[1].lower()

        if classifier_name not in ["knn", "decision_tree", "random_forest"]:
            print("Invalid classifier name.")

        else:
            cam_main(classifier_name)
