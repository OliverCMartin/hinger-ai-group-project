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
this program along with a3_game.py control the game loop. keeps scores, alternates turns, validates moves, ends the game etc.

'''


import random
import time

import cv2
from a1_state import State
from a2_agent import Agent
from collect_images import crop_hand
from gui import HingerGUI
from hand_tracking import HandTracker
from knn import knn_prediction, load_dataset


def game_over(state):
    for row in state.grid:
        for cell in row:
            if cell > 0:
                return False
    return True


def get_move(camera, tracker, data, labels, gui):

    if gui.closed:
        return "Z"

    print("\n[Human Turn] Show your ASL sign to the camera.")
    print("Press 'ENTER' to lock in your move, or 'Q' to quit/resign.")

    previous_prediction = None
    hold_start = None
    hold_duration = 1.5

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
            if prediction != previous_prediction or hold_start is None:
                previous_prediction = prediction
                hold_start = time.time()

            elapsed = time.time() - hold_start
            gui.update_camera(display_frame, prediction, elapsed * 1000)

            if elapsed >= hold_duration:
                gui.update_camera(display_frame, prediction, 0)
                return prediction
        else:
            previous_prediction = None
            hold_start = None
            gui.update_camera(display_frame, "", 0)


def play(state, agent1=None, agent2=None):
    score1 = 100
    score2 = 100

    current_player = 1
    current_agent = agent1

    winner = None
    winning_score = 0

    print("Loading ASL dataset and initializing camera + GUI...")
    data, labels = load_dataset()
    camera = cv2.VideoCapture(0)
    tracker = HandTracker()

    if not camera.isOpened():
        print("Error: Camera could not be opened.")
        return None

    gui = HingerGUI()
    last_move = None

    try:

        while not game_over(state):
            print("\nCurrent grid:")
            print(state)

            turn_text = f"Player {current_player}'s turn"
            gui.update_board(state, score1, score2, turn_text, last_move)

            if current_agent is None:
                move = get_move(camera, tracker, data, labels, gui)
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

            if move == "Z":
                if current_player == 1:
                    winner, winning_score = "Player 2", score2
                else:
                    winner, winning_score = "Player 1", score1
                break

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
            last_move = (row, col)

            if current_player == 1:
                score1 += points
                current_player = 2
                current_agent = agent2
            else:
                score2 += points
                current_player = 1
                current_agent = agent1

            print(f"AI Score: {score1} | Human Score: {score2}")
            print("-----------------------------")

        if winner is None and not gui.closed:
            if score1 > score2:
                winner = "Human" if agent1 is None else agent1.name
                winning_score = score1
            elif score2 > score1:
                winner = "Human" if agent2 is None else agent2.name
                winning_score = score2
            else:
                winner = "Draw"
                winning_score = score1

        gui.update_board(state, score1, score2, "Game Over", last_move)
        gui.show_winner(winner, score1, score2)
        gui.root.mainloop()
        return winner, winning_score

    finally:
        tracker.close()
        camera.release()
        gui.close()

def generate_board(rows=5, cols=5, active_prob=0.55, min_active=6):
    while True:
        grid = [
            [1 if random.random() < active_prob else 0 for _ in range(cols)]
            for _ in range(rows)
        ]
        active_count = sum(cell > 0 for row in grid for cell in row)
        if active_count >= min_active:
            return grid


def tester():
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]

    state = State(generate_board())
    agent1 = Agent("AI_Agent")


    result = play(state, agent1, None)
    if result is not None:
        winner, score = result
        print(f"\nGame Over! Winner: {winner} with Score: {score}")


if __name__ == "__main__":
    tester()
