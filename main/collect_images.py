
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

New (4/12): You can now choose between collecting training data
and independent test data from a new person. Test data is saved separately so it is not 
accidentally included when training the models.
'''

from pathlib import Path

import cv2
from hand_tracking import HandTracker


# Change this to your own student ID when collecting training data
STUDENT_ID = "100515689"

# The test person has a separate ID so their images are easy to identify
TEST_ID = "test_01"

IMAGES_PER_LETTER = 10
IMAGE_SIZE = 256
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# how many images have already been collected for this letter
def get_image_count(letter, dataset_path, person_id):

    letter_folder = dataset_path / letter
    pattern = f"{person_id}_{letter}_*.jpg"

    return len(list(letter_folder.glob(pattern)))


# gets the next available filename so existing images are not overwritten
def get_next_filename(letter, dataset_path, person_id):

    letter_folder = dataset_path / letter
    image_number = 1

    while True:
        filename = f"{person_id}_{letter}_{image_number}.jpg"
        image_path = letter_folder / filename

        if not image_path.exists():
            return image_path

        image_number += 1


# changing the image to be within 256x256 as the brief demands
# https://stackoverflow.com/questions/15589517/how-to-crop-an-image-in-opencv-using-python
# https://learnopencv.com/cropping-an-image-using-opencv/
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

    return cv2.resize(cropped,(IMAGE_SIZE, IMAGE_SIZE),interpolation=cv2.INTER_AREA)


def main():

    # First choose which dataset we want to collect images for
    print("\nWhat type of images would you like to collect?")
    print("1. Training data")
    print("2. Independent test data")

    choice = input("\nEnter 1 or 2: ").strip()

    if choice == "1":

        person_id = STUDENT_ID
        dataset_path = PROJECT_ROOT / "data" / "images"
        dataset_name = "Training data"

    elif choice == "2":

        person_id = TEST_ID
        dataset_path = PROJECT_ROOT / "data" / "test_images"
        dataset_name = "Independent test data"

    else:
        print("Invalid selection. Please run the program again.")
        return

    # Automatically create the main dataset folder and all 26 letter folders
    for letter in LETTERS:
        letter_folder = dataset_path / letter
        letter_folder.mkdir(parents=True, exist_ok=True)

    print(f"\nCollecting: {dataset_name}")
    print(f"Person ID: {person_id}")
    print(f"Saving images to: {dataset_path}")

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

            # detect the hand and draw the landmarks on the preview
            landmarks = tracker.process_frame(display_frame)

            # mirror the preview
            display_frame = cv2.flip(display_frame, 1)

            # display current selection and progress
            if selected_letter is None:
                status = "Select a letter: A-Z"
            else:
                count = get_image_count(
                    selected_letter, dataset_path, person_id
                )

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

            # Q to quit
            if key == ord(".") or key == ord("."):
                break

            # letter selecting
            if key != 255:
                pressed_key = chr(key).upper()

                if pressed_key in LETTERS:
                    selected_letter = pressed_key

                    count = get_image_count(
                        selected_letter, dataset_path, person_id
                    )

                    print(
                        f"Selected {selected_letter}: "
                        f"{count}/{IMAGES_PER_LETTER} images"
                    )

            # capture an image
            if key == ord(" "):

                if selected_letter is None:
                    print("Select a letter first.")
                    continue

                count = get_image_count(
                    selected_letter, dataset_path, person_id
                )

                if count >= IMAGES_PER_LETTER:
                    print(
                        f"{selected_letter} already has "
                        f"{IMAGES_PER_LETTER} images."
                    )
                    continue

                if landmarks is None:
                    print("No hand detected.")
                    continue

                # crop the original frame without drawn landmarks
                cropped_image = crop_hand(original_frame, landmarks)

                image_path = get_next_filename(
                    selected_letter, dataset_path, person_id
                )

                if cv2.imwrite(str(image_path), cropped_image):

                    new_count = get_image_count(
                        selected_letter, dataset_path, person_id
                    )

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

        # show how many images have been collected
        print(f"\n{dataset_name} collection progress:")

        total = 0

        for letter in LETTERS:

            count = get_image_count(
                letter, dataset_path, person_id
            )

            total += count

            print(f"{letter}: {count}/{IMAGES_PER_LETTER}")

        print(f"\nTotal images collected: {total}/260")


if __name__ == "__main__":
    main()
