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
Benchmarking program for running a sample of games using 2 agents across a range of depths.
Pre-generates and reuses boards for each depth to improve accuracy.
Results saved to a csv file.
Utilises headless version of game loop to save on resources/time.
Note odd/even effect may impact agents on odd depth values (odd performs worse than even)
and increasing depth value increases avg move time exponentially (factor of ~5x)
'''

import csv
from pathlib import Path

from a1_state import State
from a2_agent import Agent
from a3_advGame import generate_board
from benchmark_agents import play_headless

#SETTINGS
DEPTHS = [1, 2, 3, 4, 5]
GAMES_PER_DEPTH = 100
BASELINE = (Agent("Baseline (Depth 2)", depth=2), "alphabeta")
CSV_PATH = Path("results/depth-comparison.csv")

# tests alpha-beta across multiple search depths against fixed baseline and writes results to CSV
def run_depth_sweep():
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Depth", "Win Rate (%)", "Avg Score", "Avg Time (ms)"])

        BOARDS = [generate_board() for _ in range(GAMES_PER_DEPTH)] #pre gen the boards so luck doesnt play a factor

        for d in DEPTHS:
            test_agent = (Agent(f"AlphaBeta D{d}", depth=d), "alphabeta")
            wins = 0
            total_score = 0
            total_ms = 0.0

            for i in range(1, GAMES_PER_DEPTH + 1):
                state = State([row[:] for row in BOARDS[i - 1]])
                if i <= GAMES_PER_DEPTH // 2:
                    winner, s1, _, stats = play_headless(state, test_agent, BASELINE)
                    score, avg_ms = s1, stats["p1_avg_ms"]
                else:
                    winner, _, s2, stats = play_headless(state, BASELINE, test_agent)
                    score, avg_ms = s2, stats["p2_avg_ms"]

                if winner == test_agent[0].name:
                    wins += 1
                total_score += score
                total_ms += avg_ms

                print(f"game {i} of {GAMES_PER_DEPTH} complete")

            win_rate = round((wins / GAMES_PER_DEPTH) * 100, 1)
            avg_score = round(total_score / GAMES_PER_DEPTH, 1)
            avg_time = round(total_ms / GAMES_PER_DEPTH, 2)

            writer.writerow([f"Depth {d}", win_rate, avg_score, avg_time])
            print(f"Depth {d} done | Win Rate: {win_rate}% | Avg Move: {avg_time}ms")

    print(f"Saved summary to {CSV_PATH}")


if __name__ == "__main__":
    run_depth_sweep()
