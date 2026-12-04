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

This version uses the best trained classifier saved
by training_and_optimisation.py.
'''

import cv2
import joblib
from pathlib import Path

from collect_images import crop_hand
from hand_tracking import HandTracker

from feature_selector import FeatureSelector
from knn_model import KNNModel


# Get the path to the saved best classifier, this is made using the training_and_optimisation.py script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_classifier.joblib"


def cam_main():

    # Load the best trained classifier
    model = joblib.load(MODEL_PATH)

    print("Best classifier loaded!")

    # Open the camera
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cam could not open")
        return

    tracker = HandTracker()

    print("Camera running using best classifier")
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

            # Make a prediction using the saved classifier
            if landmarks is not None:

                prediction = model.predict([landmarks])[0]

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
    cam_main()