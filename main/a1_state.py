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
        return "\n".join(" ".join(str(cell) for cell in row) for row in self.grid)

    def move (self, letter):
        # handle conversion of letter to row, col values and making a move, provided it is legitemate
        # checking for illegal moves to be handled by a3_game
        return 0

    def numRegions(self):
        # calculates and returns the number of active regions on the board using a dfs as an int
        visited = set()
        regions = 0
        for row in range(5):
            for col in range(5):
                if self.grid[row][col] and (row, col) not in visited:
                    regions += 1
                    stack = [(row, col)]
                    visited.add((row, col))
                    while stack:
                        r, c = stack.pop()
                        directions = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]

                        for dr, dc in directions:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 5 and 0 <= nc < 5 and (nr, nc) not in visited and self.grid[nr][nc] > 0:
                                visited.add((nr, nc))
                                stack.append((nr, nc))
        return regions

    def isHinger(self, row, col):
        # check location for hinger and return a bool value
        if self.grid[row][col] == 1:
            regions = self.numRegions()
            self.grid[row][col] = 0
            newRegions = self.numRegions()
            self.grid[row][col] = 1
            return newRegions > regions
        return False

    def numHingers(self):
        # returns the number of hinger cells in the current state as an int (no position information)
        # loop through is_hinger for all 25 locations and increment a counter variable
        hingers = 0
        for row in range(5):
            for col in range(5):
                hingers += int(self.isHinger(row, col))
        return hingers

    def successors(self):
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
    print(sa)                   # should print formatted grid
    print(sa.numRegions())      # should return 2
    print(sa.isHinger(2, 2))    # should return true
    print(sa.isHinger(0, 0))    # should return false

if __name__ == "__main__":
    tester()
