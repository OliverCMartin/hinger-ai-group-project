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

Performance measuring for the agent algorithms
Includes time taken and number of nodes explored

'''

import time
from a1_state import State
from a2_agent import Agent


def main():
    #initialise an agent of each type
    mm_agent = Agent("Minimax") 
    ab_agent = Agent("Alpha-Beta")
    mcts_agent = Agent("Monte Carlo")

    s1_grid = [ #initialise a basic grid to test
            [1, 1, 0, 0, 1],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1],
        ]
    
    sa = State(s1_grid)

    #time how long each agent takes to choose its next move, number of nodes already output by next_move()
    start = time.time()
    mm_move, mm_nodes = mm_agent.next_move(sa, "minimax")
    end = time.time()
    mm_time = end - start

    start = time.time()
    ab_move, ab_nodes = ab_agent.next_move(sa, "alphabeta")
    end = time.time()
    ab_time = end - start

    start = time.time()
    mcts_move, mcts_nodes = mcts_agent.next_move(sa, "montecarlo")
    end = time.time()
    mcts_time = end - start

    #print results
    print("Grid:")
    print(sa.grid)
    print(mm_agent.name, "found move:", mm_move, "in:", str(mm_time) + "s")
    print(ab_agent.name, "found move:", ab_move, "in:", str(ab_time) + "s")
    print(mcts_agent.name, "found move:", mcts_move, "in:", str(mcts_time) + "s")

    print(mm_agent.name, "searched", mm_nodes, "nodes")
    print(ab_agent.name, "searched", ab_nodes, "nodes")
    print(mcts_agent.name, "searched", mcts_nodes, "nodes")

    return



if __name__ == "__main__":
    main()