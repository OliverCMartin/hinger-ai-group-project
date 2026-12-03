import time
import cv2
from a1_state import State
from a2_agent import Agent
from collect_images import crop_hand
from hand_tracking import HandTracker
from knn import knn_prediction, load_dataset


def game_over(state):
    for row in state.grid:
        for cell in row:
            if cell > 0:
                return False
    return True


def get_move(camera, tracker, data, labels):
    print("\n[Human Turn] Show your ASL sign to the camera.")
    print("Press 'ENTER' to lock in your move, or 'Q' to quit/resign.")

    previous_prediction = None

    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            return "Z"

        original_frame = frame.copy()
        display_frame = original_frame.copy()

        initial_landmarks = tracker.process_frame(display_frame)

        if initial_landmarks is not None:
            try:
                cropped_image = crop_hand(original_frame, initial_landmarks)
                landmarks = tracker.process_frame(cropped_image)
            except Exception:
                landmarks = None
        else:
            landmarks = None

        display_frame = cv2.flip(display_frame, 1)

        if landmarks is not None:
            prediction = knn_prediction(data, labels, landmarks, k=5)
            if prediction != previous_prediction:
                previous_prediction = prediction

            cv2.putText(
                display_frame,
                prediction,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        

        cv2.imshow("Hinger Game - ASL Input (Press ENTER to Play)", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 32:
            if previous_prediction is not None:
                print(f"-> Move captured via ASL: {previous_prediction}")
                return previous_prediction
            else:
                print("No hand/gesture detected clearly. Try again.")

        elif key == ord("q") or key == ord("Q"):
            print("Resigning game...")
            return "Z"

 
def play(state, agent1=None, agent2=None):
    score1 = 100
    score2 = 100

    current_agent = agent1

    print("Loading ASL dataset and initializing camera...")
    data, labels = load_dataset()
    camera = cv2.VideoCapture(0)
    tracker = HandTracker()

    if not camera.isOpened():
        print("Error: Camera could not be opened.")
        return None

    try:
        while not game_over(state):
            print("\nCurrent grid:")
            print(state)

            if current_agent is None:
                move = get_move(camera, tracker, data, labels)
            else:
                print(f"{current_agent.name} is thinking...")
                for _ in range(3):
                    time.sleep(0.3)
                    print(".", end="", flush=True)
                print()
                
                move = current_agent.next_move(state, "minimax")

                if isinstance(move, tuple):
                    row, col = move
                    move = chr(row * 5 + col + ord("A"))


            if state.grid[row][col] < 0:
                        print("Cell unavailable. Please choose another move.")
                        continue

            if move == "Z":
                if current_agent == agent1:
                    return "Player 2", score2
                else:
                    return "Player 1", score1

            if move is None:
                print("No valid move received.")
                continue

            value = ord(move.upper()) - ord("A")

            if value < 0 or value > 24:
                print("Invalid move letter")
                continue

            row, col = divmod(value, 5)

            if state.grid[row][col] <= 0:
                print("Cell unavailable. Please choose another move.")
                continue

            cost = state.getMoveCost(row, col)
            bonus = 100 if state.isHinger(row, col) else 0
            points = bonus - cost

            print(f"Move played: {move} | Points for move: {points}")

            state.move(move)

            if current_agent == agent1:
                score1 += points
                current_agent = agent2
            else:
                score2 += points
                current_agent = agent1

            print(f"AI Score: {score1} | Human Score: {score2}")
            print("-----------------------------")

        if score1 > score2:
            winner = "Human" if agent1 is None else agent1.name
            return winner, score1
        elif score2 > score1:
            winner = "Human" if agent2 is None else agent2.name
            return winner, score2

        return "Draw", score1

    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


def tester():
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]

    state = State(grid)
    agent1 = Agent("AI_Agent")

    winner, score = play(state, agent1, None)

    print(f"\nGame Over! Winner: {winner} with Score: {score}")


if __name__ == "__main__":
    tester()