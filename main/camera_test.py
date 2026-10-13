# Group: YOUR_GROUP_NUMBER
# Student IDs: ID1, ID2, ID3, ID4

import cv2


def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cam could not open")
        return

    print("Cam running. Q to quit.")

    #Main camera loop
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        # Mirror the video feed.
        frame = cv2.flip(frame, 1)

        cv2.imshow("Camera Test", frame)

        # Q to end feed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()