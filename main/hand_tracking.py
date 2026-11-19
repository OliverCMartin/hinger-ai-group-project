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

This contains the HandTracker class.
The class handles the landmwark detection and drawing them onto the camera.

'''

from pathlib import Path

import cv2
import mediapipe as mp

# tracking the library path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


class HandTracker:
    def __init__(self):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1)

        self.hand = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def process_frame(self, frame):

        # converting the image from BGR to RGB for MediaPipe
        # cv2 produces a different file type
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        results = self.hand.detect(mp_image)

        # no hand detected
        if not results.hand_landmarks:
            return None

            # need to return 63 "Zeroed" landmarks as per the brief

        # 21 hand landmarks.
        hand_landmarks = results.hand_landmarks[0]

        height, width, _ = frame.shape

        # changing the coordinates to pixels
        points = []

        for landmark in hand_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        # connections between the landmarks.
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),# Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),# Pointing finger
            (5, 9), (9, 10), (10, 11), (11, 12),# Middle finger
            (9, 13), (13, 14), (14, 15), (15, 16),# Ring finger
            (13, 17), (17, 18), (18, 19), (19, 20),# Little finger
            (0, 17)# Palm
        ]

        # draw the connections first, behind the points
        for start, end in connections:
            # start end colour thickness?
            cv2.line(frame, points[start], points[end], (0, 255, 0), 10)

        # draw a circle at every landmark
        for point in points:
            # thickness, colour, filled in
            cv2.circle(frame, point, 5, (0, 0, 255), -1)

        # return landmarks (63)
        landmarks = []

        for landmark in hand_landmarks:
            landmarks.extend([landmark.x, landmark.y, landmark.z])

        return landmarks
# for reference later mediapipe returns 63 features (21 LANDMARKS in X Y Z for 63 features)

    def close(self):
        self.hand.close()
