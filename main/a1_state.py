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

    #initialises a state object
    def __init__ (self, grid):
        self.grid = copy.deepcopy(grid)

    #returns a string representation of the current board
    def __str__(self):
        return "\n".join(" ".join(str(cell) for cell in row) for row in self.grid)

    # applies a move to the board by updating the specified cell
    def move (self, letter):
        if len(letter) != 1: return False
        value = ord(letter.upper()) - ord("A")
        coords = divmod(value, 5)
        if 0 <= value < 25 and self.grid[coords[0]][coords[1]] > 0:
            self.grid[coords[0]][coords[1]] -= 1
            return True

        return False

    # calculates and returns the number of active regions on the board using a dfs as an int
    def numRegions(self):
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

    # returns true if clearing the cell increases number of regions
    def isHinger(self, row, col):
        if self.grid[row][col] == 1:
            regions = self.numRegions()
            self.grid[row][col] = 0
            newRegions = self.numRegions()
            self.grid[row][col] = 1

            return newRegions > regions
        return False

    # returns the number of hinger cells in the current state as an int (no positional information)
    def numHingers(self):
        hingers = 0
        for row in range(5):
            for col in range(5):
                hingers += int(self.isHinger(row, col))
        return hingers

    # generates each possible next state, calculates its score and includes row and column values for the move one at a time
    def successorsWithMoves(self):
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

    # just calls successorsWithMoves and discards everything but the state to match spec
    def successors(self):
        for _, next_state, _ in self.successorsWithMoves():
            yield next_state

    # calculates and returns the cost of a specified move
    def getMoveCost(self, row, col):
        cost = 0
        for dr, dc in self.directions:
            nr, nc = row + dr, col + dc
            if 0 <= nr < 5 and 0 <= nc < 5 and self.grid[nr][nc] > 0:
                cost += 1
        return cost

    # returns true if a state has no active cells (is terminal)
    def isTerminal(self):
        terminal = [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0]
        ]

        return self.grid == terminal



# tests methods against a sample grid
def tester():
    s1_grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]
    sa = State(s1_grid)
    print("Initial board:")
    print(sa)                                   # should print the formatted 5x5 grid
    print("Regions:", sa.numRegions())          # should return 2
    print("isHinger(2, 2):", sa.isHinger(2, 2)) # should return True
    print("isHinger(0, 0):", sa.isHinger(0, 0)) # should return False
    print("Num hingers:", sa.numHingers())      # should return 2 -> (1, 1) and (2, 2)
    print("Move cost(3, 4):", sa.getMoveCost(3, 4))  # should return 4
    print("isTerminal (active):", sa.isTerminal())   # should return False

    succ_moves = list(sa.successorsWithMoves())
    succ_states = list(sa.successors())
    print("Successors count:", len(succ_states))     # should return 11 (one per active cell)
    print("First move & points:", succ_moves[0][0], succ_moves[0][2])  # should be (0, 0) and -3

    print("Move 'A' (valid):", sa.move("A"))         # should return True
    print("Move 'A' again (empty):", sa.move("A"))   # should return False
    print("Move 'AA' (invalid):", sa.move("AA"))     # should return False

    empty_state = State([[0] * 5 for _ in range(5)])
    print("isTerminal (empty):", empty_state.isTerminal())  # should return True

if __name__ == "__main__":
    tester()
