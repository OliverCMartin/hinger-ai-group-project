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

- Integrates GUI, hand tracking, kNN hand sign recognition with 1.5 second hold to confirm timer
- Supports any combination of human and AI players (Minimax, Alpha-Beta, Monte Carlo) on a randomly generated 5x5 board
- Controls game loop, move validation, scoring, and win/draw detection
- logs match history to csv file (players, scores, outcome, move count, avg move time, move history)

RUN THIS FILE TO PLAY!!
'''


import csv
import random
import time
from pathlib import Path

import cv2
from a1_state import State
from a2_agent import Agent
from collect_images import crop_hand
from gui import HingerGUI
from hand_tracking import HandTracker
from knn import knn_prediction, load_dataset

# returns true if not active cells remain on the board
def game_over(state):
    for row in state.grid:
        for cell in row:
            if cell > 0:
                return False
    return True

# captures webcam frames and returns corresponding letter after it is held for 1.5 seconds
def get_move(camera, tracker, data, labels, gui):
    previous_prediction = None
    hold_start = None
    hold_duration = 1.5

    while True:
        if gui.closed:
            return "Z"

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
            except (ValueError, IndexError, ZeroDivisionError, RuntimeError, cv2.error):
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


MODE_MAP = {
    "Minimax": "minimax",
    "Alphabeta": "alphabeta",
    "Monte Carlo": "montecarlo",
}

# returns an (agent, mode) tuple for ai selections or (none, none) for human players
def create_player(choice, player_num):
    if choice == "Human":
        return None, None
    return Agent(f"Player {player_num} ({choice})"), MODE_MAP[choice]

# runs a single match loop, manages turns, validates moves, handles scoring and times moves for stats
def play(state, player1, player2, camera, tracker, data, labels, gui):
    agent1, mode1 = player1
    agent2, mode2 = player2

    score1 = 100
    score2 = 100

    move_history = []
    p1_times = []
    p2_times = []

    current_player = 1
    current_agent, current_mode = agent1, mode1
    last_move = None
    winner = None

    while not game_over(state):
        if gui.closed:
            break

        turn_text = f"Player {current_player}'s turn"
        gui.update_board(state, score1, score2, turn_text, last_move)

        turn_start = time.perf_counter()
        if current_agent is None:
            move = get_move(camera, tracker, data, labels, gui)
        else:
            move = current_agent.next_move(state, current_mode)[0]

            if isinstance(move, tuple):
                row, col = move
                move = chr(row * 5 + col + ord("A"))
        turn_ms = (time.perf_counter() - turn_start) * 1000

        if move == "Z":
            if current_player == 1:
                winner = "Player 2"
            else:
                winner = "Player 1"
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

        state.move(move)
        move_history.append(move.upper())
        if current_player == 1:
            p1_times.append(turn_ms)
        else:
            p2_times.append(turn_ms)

        last_move = (row, col)

        if current_player == 1:
            score1 += points
            current_player = 2
            current_agent, current_mode = agent2, mode2
        else:
            score2 += points
            current_player = 1
            current_agent, current_mode = agent1, mode1

    if winner is None:
        if score1 > score2:
            winner = "Player 1" if agent1 is None else agent1.name
        elif score2 > score1:
            winner = "Player 2" if agent2 is None else agent2.name
        else:
            winner = "Draw"

    if not gui.closed:
        gui.update_board(state, score1, score2, "Game Over", last_move)

    stats = {
        "moves": move_history,
        "p1_avg_ms": sum(p1_times) / len(p1_times) if p1_times else 0,
        "p2_avg_ms": sum(p2_times) / len(p2_times) if p2_times else 0,
    }
    return winner, score1, score2, stats

# initialises the camera, asl dataset, gui then manages the menu, game and game-over screens
def run_app():
    print("Loading ASL dataset and initializing camera + GUI...")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Error: Camera could not be opened.")
        return

    data, labels = load_dataset()
    tracker = HandTracker()
    gui = HingerGUI()

    try:
        while not gui.closed:
            selection = gui.show_menu()
            if selection is None:
                break

            p1_choice, p2_choice = selection
            player1 = create_player(p1_choice, 1)
            player2 = create_player(p2_choice, 2)
            has_human = "Human" in (p1_choice, p2_choice)

            while not gui.closed:
                gui.show_game(show_camera=has_human)
                state = State(generate_board())
                winner, score1, score2, stats = play(
                    state, player1, player2, camera, tracker, data, labels, gui
                )

                if gui.closed:
                    break

                log_game(p1_choice, p2_choice, winner, score1, score2, stats)

                action = gui.show_winner(winner, score1, score2)
                if action != "again":
                    break

    finally:
        tracker.close()
        camera.release()
        gui.close()

# generates random 5x5 starting board containing at least the minimum num of active cells
def generate_board(rows=5, cols=5, active_prob=0.55, min_active=6):
    while True:
        grid = [
            [1 if random.random() < active_prob else 0 for _ in range(cols)]
            for _ in range(rows)
        ]
        active_count = sum(cell > 0 for row in grid for cell in row)
        if active_count >= min_active:
            return grid

# appends match outcomes, average move times and move history to a csv file
def log_game(p1_name, p2_name, winner, score1, score2, stats, filename: str | Path = "results/game_log.csv"):
    file_path = Path(filename)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not file_path.exists()

    with file_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "player1", "player2", "winner", "score1", "score2",
                "total_moves", "p1_avg_ms", "p2_avg_ms", "move_history"
            ])
        writer.writerow([
            p1_name,
            p2_name,
            winner,
            score1,
            score2,
            len(stats["moves"]),
            round(stats["p1_avg_ms"], 2),
            round(stats["p2_avg_ms"], 2),
            "-".join(stats["moves"]),
        ])


if __name__ == "__main__":
    run_app()
