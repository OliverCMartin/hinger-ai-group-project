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
and live ASL guesture recognition.

'''


#import math unused?

import cv2
from collect_images import crop_hand
from hand_tracking import HandTracker
from knn import knn_prediction, load_dataset

'''
#Due to the new landmark dataset, the landmarks also now need to be normalised before being used for detection.
def normalise_landmarks(landmarks):

    wrist_x = landmarks[0]
    wrist_y = landmarks[1]
    wrist_z = landmarks[2]

    distances = []

    for i in range(21):
        x = landmarks[i * 3] - wrist_x
        y = landmarks[i * 3 + 1] - wrist_y
        z = landmarks[i * 3 + 2] - wrist_z

        distance = math.sqrt(x**2 + y**2 + z**2)
        distances.append(distance)

    scale = max(distances)

    if scale == 0:
        return None

    normalised = []

    for i in range(21):
        x = (landmarks[i * 3] - wrist_x) / scale
        y = (landmarks[i * 3 + 1] - wrist_y) / scale
        z = (landmarks[i * 3 + 2] - wrist_z) / scale

        normalised.extend([x, y, z])

    return normalised
'''

def cam_main():

    data, labels = load_dataset()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cam could not open")
        return

    tracker = HandTracker()

    print("Camera running. Press Q to quit.")

    previous_prediction = None

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            # original copy of the camra frame
            original_frame = frame.copy()

            # draw the landmarks on the hand
            display_frame = original_frame.copy()
            initial_landmarks = tracker.process_frame(display_frame)

            if initial_landmarks is not None:

                # crop the hand
                cropped_image = crop_hand(original_frame, initial_landmarks)

                # extract the landmarks
                landmarks = tracker.process_frame(cropped_image)

            else:
                landmarks = None

            # mirror the video
            display_frame = cv2.flip(display_frame, 1)

            '''
            # Print coordinates
            if landmarks is not None:
                print(landmarks)
            '''

            if landmarks is not None:

                prediction = knn_prediction(data, labels, landmarks, k=5)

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
