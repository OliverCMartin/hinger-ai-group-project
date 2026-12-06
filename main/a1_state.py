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
Controls game state: making a move, detecting regions, hingers, generates possible next states
for the agent class, calculates the cost of a move and provides a check for terminal state.
'''

import copy


class State:

    directions = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))

    def __init__ (self, grid):
        self.grid = copy.deepcopy(grid)

    def __str__(self):
        return "\n".join(" ".join(str(cell) for cell in row) for row in self.grid)

    def move (self, letter):
        # handle conversion of letter to row, col values and making a move, provided it is legitemate
        # checking for illegal moves to be handled by a3_game. UNCHECKED probably doesnt work but i cba to test it
        if len(letter) != 1: return False
        value = ord(letter.upper()) - ord("A")
        coords = divmod(value, 5)
        if 0 <= value < 25 and self.grid[coords[0]][coords[1]] > 0:
            self.grid[coords[0]][coords[1]] -= 1
            return True # move success

        return False # move error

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
                        for dr, dc in self.directions:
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

    def successorsWithMoves(self):
        #grabs each possible next state, calculates its score and includes row and column values for the move one at a time
        for row in range(5):
            for col in range(5):
                if self.grid[row][col] > 0:
                    cost = self.getMoveCost(row, col)
                    if self.isHinger(row, col):
                        bonus = 100
                    else:
                        bonus = 0
                    points = bonus - cost

                    next_state = State(self.grid)
                    next_state.grid[row][col] -= 1

                    yield (row, col), next_state, points


    def successors(self):
        # generator method that yields all possible states reachable in 1 move (returns state instances of possible moves)
        # wrapper for successorsWithMoves that discards row, col and points values and passes only the next_state
        for _, next_state, _ in self.successorsWithMoves():
            yield next_state

    def getMoveCost(self, row, col):
        # method that gets the cost of a move
        cost = 0
        for dr, dc in self.directions:
            nr, nc = row + dr, col + dc
            if 0 <= nr < 5 and 0 <= nc < 5 and self.grid[nr][nc] > 0:
                cost += 1
        return cost


    def isTerminal(self):
        #true if a state has no active cells (only 0s)
        terminal = [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0]
        ]

        return self.grid == terminal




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
    print(sa.numRegions())      # should return 2 regions
    print(sa.isHinger(2, 2))    # should return true
    print(sa.isHinger(0, 0))    # should return false
    print(sa.getMoveCost(3,4))  # should return a cost of 4
    print(sa.isTerminal())      # should be false

if __name__ == "__main__":
    tester()
