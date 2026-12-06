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
Implements the core console-based game loop:
- Manages turn switching between human and AI players
- Validates player moves, updates the game state, and calculates player points
- Detects game-over conditions and reports final scores and the winner
'''

import time

from a1_state import State
from a2_agent import Agent


def game_over(state):
    for row in state.grid:
        for cell in row:
            if cell > 0:
                return False
    return True



def play(state, agent1=None, agent2=None):

    score1 = 100
    score2 = 100

    current_agent = agent1

    while not game_over(state):

        if current_agent is None:
            move = input("Enter move (A-Y): ").upper()
        else:

            print("AI thinking")

            for _ in range(3):
                time.sleep(0.5)
                print(".", end="", flush=True)

            print()
            move = current_agent.next_move(state, "minimax")[0]


            if isinstance(move, tuple):
                row, col = move
                move = chr(row * 5 + col + ord("A"))



        if move == "Z":
            if current_agent == agent1:
                return "Player 2", score2
            else:
                return "Player 1", score1


        value = ord(move) - ord("A")

        if value < 0 or value > 24:
            print("Invalid move")
            continue

        row, col = divmod(value, 5)

        if state.grid[row][col] == 0:
            print("Cell already used")
            continue

        cost = state.getMoveCost(row, col)

        if state.isHinger(row, col):
            bonus = 100
        else:
            bonus = 0

        points = bonus - cost
        print(f"Points for move: {points}")
        print()

        state.move(move)

        print("Current grid:")
        print(state)

        if current_agent == agent1:
            score1 += points
            current_agent = agent2
        else:
            score2 += points
            current_agent = agent1

        print(f"Move: {move}")
        print(f"AI Score: {score1}")
        print(f"Player Score: {score2}")
        print("-----------------------------")
        print()

    if score1 > score2:

        if agent1 is None:
            winner = "Human"
        else:
            winner = agent1.name

        return winner, score1

    elif score2 > score1:

        if agent2 is None:
            winner = "Human"
        else:
            winner = agent2.name

        return winner, score2

    return "Draw", score1



def tester():

    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]

    state = State(grid)

    agent1 = Agent("Agent1")

    winner, score = play(state, agent1, None)

    print(f"Winner: {winner}")
    print(f"Score: {score}")

if __name__ == "__main__":
    tester()
