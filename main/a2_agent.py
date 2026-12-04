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

from a1_state import State


class Agent:
    def __init__(self, name):
        self.name = name
        self.modes = ["minimax", "alphabeta"]


    def __str__(self):
        return "Agent: ", self.name, "Modes: ", self.modes


    def minimax(self, state, depth, isMaximising, score_diff):

        if depth == 3 or state.isTerminal(): #check if state is terminal or max depth reached
            return score_diff

        moves = state.successorsWithMoves() #get all possible moves and info

        if isMaximising:
            best = float('-inf')
            for mv in moves:
                child = mv[1] #make copy of chosen state
                child_score = score_diff + mv[2] #make copy of current score difference and increase it
                best = max(best, self.minimax(child, depth+1, False, child_score)) #call minimax again, swapping to minimising

            return best

        else:
            best = float('inf')
            for mv in moves:
                child = mv[1]
                child_score = score_diff - mv[2] #minus for second player as using score difference
                best = min(best, self.minimax(child, depth+1, True, child_score)) #swapping to maximising

            return best


    def alphabeta(self, state, depth, isMax, score_diff, alpha, beta):

        if depth == 3 or state.isTerminal(): #check if state is terminal or max depth reached
            return score_diff

        moves = state.successorsWithMoves() #get all possible moves and info

        #same foundation as minimax
        if isMax:
            best = float('-inf')
            for mv in moves:
                child = mv[1]
                child_score = score_diff + mv[2]
                best = max(best, self.alphabeta(child, depth+1, False, child_score, alpha, beta))

                alpha = max(alpha, best) #increase alpha accordingly

                if beta <= alpha: #skip searching through a path of moves as they will not give a better score
                    break

            return best
        
        else:
            best = float('inf')
            for mv in moves:
                child = mv[1]
                child_score = score_diff - mv[2]
                best = min(best, self.alphabeta(child, depth+1, True, child_score, alpha, beta))

                beta = min(beta, best) #decrease beta accordingly

                if beta <= alpha:
                     break

            return best


    def next_move(self, state, mode):
        bestScore = float('-inf') #initialise best score and move
        bestMove = ()

        originalState = state #save the current state
        moves = state.successorsWithMoves()

        for mv in moves:
            #print("--------------------------------")
            #print("Removing:", mv[0])
            #print("Cost:", mv[2])
            child = mv[1]
            if mode == "minimax": #check which algorithm the agent is using
                endScore = self.minimax(child, 0, False, mv[2])
            elif mode == "alphabeta":
                endScore = self.alphabeta(child, 0, False, mv[2], float('-inf'), float('inf'))

            state = originalState #restore the state 

            #print("Best next score:", endScore)
            #print("Current best score:", bestScore)
            #print("Current best move:", bestMove)

            if endScore > bestScore: #change best score and move if a better one is found
                bestScore = endScore
                bestMove = mv[0]

        return bestMove

'''def tester():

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

    print(sa.grid)


tester()'''
