# Group: YOUR_GROUP_NUMBER
# Student IDs: ID1, ID2, ID3, ID4

import cv2
from hand_tracking import HandTracker


def cam_main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cam could not open")
        return

    tracker = HandTracker()

    print("Camera running. Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            #mirror the video.
            frame = cv2.flip(frame, 1)

            # detect the hand and draw the landmarks on the hand
            landmarks = tracker.process_frame(frame)

            '''
            # Print coordinates
            if landmarks is not None:
                print(landmarks)
            '''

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