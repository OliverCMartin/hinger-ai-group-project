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

This contains the program to collect the required images for the training data.
The program provides an easier way to collect the images,
by allowing the selection of the letter you can take a photo,
and it will crop, rename, sort and save them.

'''

import cv2
from pathlib import Path
from hand_tracking import HandTracker

STUDENT_ID = "100485591" #MAKE SURE YOU CHANGE THIS PER PERSON
IMAGES_PER_LETTER = 10.
IMAGE_SIZE = 256 #256x256 as expceted by brief
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "images"

#how many images are already made
def get_image_count(letter):
    letter_folder = DATASET_PATH / letter
    pattern = f"{STUDENT_ID}_{letter}_*.jpg"

    return len(list(letter_folder.glob(pattern)))

#just changes the file name to make sure it doesnt overwrite anything
def get_next_filename(letter):
    letter_folder = DATASET_PATH / letter
    image_number = 1

    while True:
        filename = f"{STUDENT_ID}_{letter}_{image_number}.jpg"
        image_path = letter_folder / filename

        if not image_path.exists():
            return image_path

        image_number += 1

#changing the image to be withing 255x255 as the brief demands
#https://stackoverflow.com/questions/15589517/how-to-crop-an-image-in-opencv-using-python
#https://learnopencv.com/cropping-an-image-using-opencv/
def crop_hand(frame, landmarks):

    height, width, _ = frame.shape

    xs = landmarks[0::3]
    ys = landmarks[1::3]

    x_min = int(min(xs) * width)
    x_max = int(max(xs) * width)
    y_min = int(min(ys) * height)
    y_max = int(max(ys) * height)

    box_width = x_max - x_min
    box_height = y_max - y_min

    side_length = int(max(box_width, box_height) * 1.4)
    side_length = max(1, min(side_length, width, height))

    centre_x = (x_min + x_max) // 2
    centre_y = (y_min + y_max) // 2

    x1 = centre_x - side_length // 2
    y1 = centre_y - side_length // 2

    x1 = max(0, min(x1, width - side_length))
    y1 = max(0, min(y1, height - side_length))

    x2 = x1 + side_length
    y2 = y1 + side_length

    cropped = frame[y1:y2, x1:x2]

    return cv2.resize(cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)



def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not open camera.")
        return

    tracker = HandTracker()
    selected_letter = None

    print("\nPress A-Z to select a letter.")
    print("Press SPACE to capture an image.")
    print("Press Q to quit.\n")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            original_frame = frame.copy()
            display_frame = frame.copy()

            landmarks = tracker.process_frame(display_frame)

            #mirror the preview.
            display_frame = cv2.flip(display_frame, 1)

            # Display current selection and progress.
            if selected_letter is None:
                status = "Select a letter: A-Z"
            else:
                count = get_image_count(selected_letter)
                status = (
                    f"Letter: {selected_letter} | "
                    f"Images: {count}/{IMAGES_PER_LETTER}"
                )

            cv2.putText(
                display_frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                "SPACE: Capture | Q: Quit",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("ASL Image Collection", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("."):
                break

            # letter selecting
            if key != 255:
                pressed_key = chr(key).upper()

                if pressed_key in LETTERS:
                    selected_letter = pressed_key
                    count = get_image_count(selected_letter)

                    print(
                        f"Selected {selected_letter}: "
                        f"{count}/{IMAGES_PER_LETTER} images"
                    )

            # Capture an image.
            if key == ord(" "):

                if selected_letter is None:
                    print("Select a letter first.")
                    continue

                count = get_image_count(selected_letter)

                if count >= IMAGES_PER_LETTER:
                    print(
                        f"{selected_letter} already has "
                        f"{IMAGES_PER_LETTER} images."
                    )
                    continue

                if landmarks is None:
                    print("No hand detected.")
                    continue

                # Crop the original frame without drawn landmarks.
                cropped_image = crop_hand(original_frame, landmarks)
                image_path = get_next_filename(selected_letter)

                if cv2.imwrite(str(image_path), cropped_image):
                    new_count = get_image_count(selected_letter)

                    print(
                        f"Saved {image_path.name} "
                        f"({new_count}/{IMAGES_PER_LETTER})"
                    )
                else:
                    print("Could not save image.")

    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()

        print("\nCollection progress:")

        total = 0

        for letter in LETTERS:
            count = get_image_count(letter)
            total += count
            print(f"{letter}: {count}/{IMAGES_PER_LETTER}")

        print(f"\nTotal images collected: {total}/260")


if __name__ == "__main__":
    main()
