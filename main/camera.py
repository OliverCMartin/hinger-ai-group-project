# Group: YOUR_GROUP_NUMBER
# Student IDs: ID1, ID2, ID3, ID4

import cv2
from knn import knn_prediction, load_dataset
from hand_tracking import HandTracker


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

            #mirror the video.
            #frame = cv2.flip(frame, 1)

            # detect the hand and draw the landmarks on the hand
            landmarks = tracker.process_frame(frame)

            '''
            # Print coordinates
            if landmarks is not None:
                print(landmarks)
            '''

            if landmarks is not None:

                prediction = knn_prediction(data, labels, landmarks, k = 2)

                if prediction != previous_prediction:
                    print("Predicted ASL letter:", prediction)
                    previous_prediction = prediction

                else:
                    previous_prediction = None
                    
            cv2.imshow("Hand Tracking", frame)

            # Q to quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    cam_main()