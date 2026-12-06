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

Controls the agents that play the game
Contains 3 different game playing algorithms that can be chosen to use in the game:
Minimax, Alpha-Beta Pruning and Monte Carlo Tree Search (MCTS)
Uses a chosen algorithm to choose its next best move

'''

import math
import random

from a1_state import State  # noqa: F401


class Agent:
    def __init__(self, name="A03", depth=3, modes=["minimax", "alphabeta", "montecarlo"]):
        self.name = name
        self.depth = depth
        self.modes = modes


    def __str__(self):
        return f"Agent: {self.name}, Depth: {self.depth}, Modes: {self.modes}"


    def minimax(self, state, depth, isMax, score_diff):

        if depth == self.depth or state.isTerminal(): #check if state is terminal or max depth reached
            return score_diff, 1

        moves = state.successorsWithMoves() #get all possible moves and info
        total_nodes = 1

        if isMax:
            best = float('-inf')
            for mv in moves:
                child = mv[1] #make copy of chosen state
                child_score = score_diff + mv[2] #make copy of current score difference and increase it
                score, child_nodes = self.minimax(child, depth+1, False, child_score) #call minimax again, swapping to minimising
                best = max(best, score)
                total_nodes += child_nodes #increase nodes visited

            return best, total_nodes

        else:
            best = float('inf')
            for mv in moves:
                child = mv[1]
                child_score = score_diff - mv[2] #minus for second player as using score difference
                score, child_nodes = self.minimax(child, depth+1, True, child_score) #call minimax, swapping to maximising
                best = min(best, score)
                total_nodes += child_nodes

            return best, total_nodes


    def alphabeta(self, state, depth, isMax, score_diff, alpha, beta):

        if depth == self.depth or state.isTerminal(): #check if state is terminal or max depth reached
            return score_diff, 1

        moves = state.successorsWithMoves() #get all possible moves and info
        total_nodes = 1

        #same foundation as minimax
        if isMax:
            best = float('-inf')
            for mv in moves:
                child = mv[1]
                child_score = score_diff + mv[2]
                score, child_nodes = self.alphabeta(child, depth+1, False, child_score, alpha, beta)
                best = max(best, score)
                total_nodes += child_nodes

                alpha = max(alpha, best) #increase alpha accordingly

                if beta <= alpha: #skip searching through certain moves as they will not give a better score
                    break

            return best, total_nodes

        else:
            best = float('inf')
            for mv in moves:
                child = mv[1]
                child_score = score_diff - mv[2]
                score, child_nodes = self.alphabeta(child, depth+1, True, child_score, alpha, beta)
                best = min(best, score)
                total_nodes += child_nodes

                beta = min(beta, best) #decrease beta accordingly

                if beta <= alpha:
                     break

            return best, total_nodes


    def mcts(self, root_state, current_score_diff):
        #keep track of the tree using dictionaries with states as keys
        children = {}
        visits = {}
        total_score = {}
        bias = math.sqrt(2) #common value used for bias

        for i in range(5000):
            state = root_state
            moves = state.successorsWithMoves()
            path = [state]
            score_diff = current_score_diff

            #selection using UCB scoring

            while children.get(state):
                best_child = None
                best_ucb = float('-inf')

                for child in children[state]: #loop through current state's children

                    if visits.get(child, 0) == 0: #if child has no visits set ucb to inf, otherwise calculate ucb score
                        ucb = float('inf') 
                    else:
                        exploit = total_score[child] / visits[child]
                        explore = math.sqrt(math.log(visits[state])/visits[child])
                        ucb = exploit + bias * explore

                    if ucb > best_ucb: #keep child with highest ucb score
                        best_ucb = ucb
                        best_child = child

                if best_child is None:
                    break
                
                state = best_child
                path.append(state)

            #expansion
            moves = state.successorsWithMoves()

            if state not in children:
                children[state] = [mv[1] for mv in moves] #add the current state and its children to the tree

                if children[state]:
                    state = random.choice(children[state]) #choose random child from current state for beginning of simulation
                    path.append(state)

            #simulation
            depth = len(path) - 1
            isMax = (depth % 2 == 0) #using the current length of the path taken to make sure isMax is correct

            #random play through until game ends
            while not state.isTerminal():
                move_list = list(state.successorsWithMoves())
                mv = random.choice(move_list)

                state = mv[1]

                if isMax:
                    score_diff += mv[2]
                else:
                    score_diff -= mv[2]

                isMax = not isMax

            #back-propagation

            for state in reversed(path): #goes back through the path to increment visits and scores

                visits[state] = visits.get(state, 0) + 1
                total_score[state] = total_score.get(state, 0) + score_diff


        best_child = max(children[root_state], key=lambda child: visits.get(child, 0))

        #total the nodes visited
        total_visits = 0
        for i in visits:
            total_visits += visits[i]

        return best_child, total_visits


    def next_move(self, state, mode):
        bestScore = float('-inf') #initialise best score and move
        bestMove = ()

        originalState = state #save the current state
        moves = state.successorsWithMoves()

        #check which algorithm the agent is using
        if mode == "montecarlo":
            best_child, nodes_visited = self.mcts(state, 0)

            for mv in moves:
                if mv[1].grid == best_child.grid:
                    bestMove = mv[0]

        else:
            for mv in moves:
                child = mv[1]
                if mode == "minimax": 
                    endScore, nodes_visited = self.minimax(child, 0, False, mv[2])
                elif mode == "alphabeta":
                    endScore, nodes_visited = self.alphabeta(child, 0, False, mv[2], float('-inf'), float('inf'))
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                state = originalState #restore the state

                if endScore > bestScore: #change best score and move if a better one is found
                    bestScore = endScore
                    bestMove = mv[0]

        return bestMove, nodes_visited

def tester():

    test = Agent("AO3")

    s1_grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]
    sa = State(s1_grid)

    test = Agent("AO3")

    print(test.__str__())

    print(test.next_move(sa, "minimax"))
    print(test.next_move(sa, "alphabeta"))
    print(test.next_move(sa, "montecarlo"))

    print(sa.grid)


if __name__ == "__main__":
    tester()
