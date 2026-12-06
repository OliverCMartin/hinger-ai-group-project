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
Benchmarking program for running a sample of games using 2 agents with statistics saved to a csv file.
Alternates starting positions to account for 1st move advantage.
Utilises headless version of game loop to save on resources/time.
'''

import time
from pathlib import Path

from a1_state import State
from a3_advGame import create_player, game_over, generate_board, log_game

#SETTINGS ⛭⛭⛭!
PLAYER_1 = "Alphabeta"
PLAYER_2 = "Monte Carlo"
NUM_GAMES = 100
OUTPUT_NAME = "alphabeta-vs-montecarlo"
OVERWRITE = True

# runs a single AI vs AI match without gui and returns winner, scores and move timings
def play_headless(state, player1, player2):
    agent1, mode1 = player1
    agent2, mode2 = player2

    score1 = 100
    score2 = 100

    move_history = []
    p1_times = []
    p2_times = []

    current_player = 1
    current_agent, current_mode = agent1, mode1

    while not game_over(state):
        turn_start = time.perf_counter()
        move = current_agent.next_move(state, current_mode)[0]
        turn_ms = (time.perf_counter() - turn_start) * 1000

        if isinstance(move, tuple):
            row, col = move
            move = chr(row * 5 + col + ord("A"))

        value = ord(move.upper()) - ord("A")
        row, col = divmod(value, 5)

        cost = state.getMoveCost(row, col)
        bonus = 100 if state.isHinger(row, col) else 0
        points = bonus - cost

        state.move(move)
        move_history.append(move.upper())
        if current_player == 1:
            p1_times.append(turn_ms)
            score1 += points
            current_agent, current_mode = agent2, mode2
            current_player = 2
        else:
            p2_times.append(turn_ms)
            score2 += points
            current_agent, current_mode = agent1, mode1
            current_player = 1

    if score1 > score2:
        winner = agent1.name
    elif score2 > score1:
        winner = agent2.name
    else:
        winner = "Draw"

    stats = {
        "moves": move_history,
        "p1_avg_ms": sum(p1_times) / len(p1_times) if p1_times else 0,
        "p2_avg_ms": sum(p2_times) / len(p2_times) if p2_times else 0,
    }
    return winner, score1, score2, stats

# runs a sample of matches with alternated starting turns and logs the results to CSV
def run_benchmark():
    csv_path = Path("results") / f"{OUTPUT_NAME}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and OVERWRITE:
        csv_path.unlink()

    player1 = create_player(PLAYER_1, 1)
    player2 = create_player(PLAYER_2, 2)

    for i in range(1, NUM_GAMES + 1):
        state = State(generate_board())
        if i <= NUM_GAMES // 2:
            winner, score1, score2, stats = play_headless(state, player1, player2)
            log_game(PLAYER_1, PLAYER_2, winner, score1, score2, stats, filename=csv_path)
        else:
            winner, score1, score2, stats = play_headless(state, player2, player1)
            swapped_stats = {
                "moves": stats["moves"],
                "p1_avg_ms": stats["p2_avg_ms"],
                "p2_avg_ms": stats["p1_avg_ms"],
            }
            log_game(PLAYER_1, PLAYER_2, winner, score2, score1, swapped_stats, filename=csv_path)


        print(f"game {i} of {NUM_GAMES} complete")

    print(f"Completed and saved to: {csv_path}")



if __name__ == "__main__":
    run_benchmark()
