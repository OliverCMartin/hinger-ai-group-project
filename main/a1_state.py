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


'''

import copy

class State:
    def __init__ (self, grid):
        self.grid = copy.deepcopy(grid)

    def __str__(self):
        return "\n".join(" ").join(str(cell) for cell in row) for row in self.grid)

    def move (self, letter):
        # handle conversion of letter to row, col values and making a move, provided it is legitemate
        # checking for illegal moves to be handled by a3_game
        return 0

    def numRegions(self, grid):
        # calculates and returns the number of active regions on the board as an int (no position information)
        regions = 0
        return regions

    def numHingers(self, grid):
        # returns the number of hinger cells in the current state as an int (no position information)
        hingers = 0
        return hingers

    def successors(self, grid):
        # generator method that yields all possible states reachable in 1 move (returns state instances of possible moves)
        states = 0
        return states


def tester():
    s1_grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]
    sa = State(s1_grid)
    print(sa)

if __name__ == "__main__":
    tester()
