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
from a1_state import State

class Agent:
    def __init__(self, name):
        self.name = name
        self.modes = ["minimax", "alphabeta"]


    def __str__(self):
        return "Agent: ", self.name, "Modes: ", self.modes


    def minimax(self, state, depth, isMaximising, score_diff):
        
        if depth == 2: #check if state is terminal or max depth reached
            return score_diff
        
        moves = state.successorsWithMoves()

        if isMaximising:
            best = -1000000
            for mv in moves:
                #print(mv[2])
                child = copy.deepcopy(mv[1]) #make copy of chosen state
                child_score = score_diff + mv[2] #make copy of current score and increase it
                best = max(best, self.minimax(child, depth+1, False, child_score)) #call minimax again, swapping to minimising

            return best

        else:
            best = 1000000
            for mv in moves:
                child = copy.deepcopy(mv[1])
                child_score = score_diff - mv[2]
                best = min(best, self.minimax(child, depth+1, True, child_score))

            return best


    def alphabeta(self, state, depth, isMax, score_diff, alpha, beta):

        #check if state is terminal

        if depth == 1:
            return best

        moves = state.successorsWithMoves()

        if isMax:
            best = -1000000
            for mv in moves:
                child = copy.deepcopy(mv[1])
                child_score = score_diff + mv[2]
                best = max(best, self.alphabeta(child, depth+1, False, child_score, alpha, beta))

                if best >= beta:
                    return best

                alpha = max(alpha, best)
        else:
            best = -1000000
            for mv in moves:
                child = copy.deepcopy(mv[1])
                child_score = score_diff + mv[2]
                best = min(best, self.alphabeta(child, depth+1, True, child_score, alpha, beta))
            
                if best <= alpha:
                     return best
            
                beta = min(beta, best)


    def next_move(self, state, mode):
        bestScore = -1000000
        bestMove = ()

        originalState = state
        moves = state.successorsWithMoves()

        for mv in moves:
            #print("--------------------------------")
            #print("Removing:", mv[0])
            #print("Cost:", mv[2])
            child = copy.deepcopy(mv[1])
            if mode == "minimax":
                endScore = self.minimax(child, 0, False, mv[2])
            elif mode == "alphabeta":
                endScore = self.alphabeta(child, 0, False, mv[2], -1000000, 1000000)
            
            state = originalState
            #print("Best next score:", endScore)
            #print("Current best score:", bestScore)
            #print("Current best move:", bestMove)

            if endScore > bestScore:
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

    print(sa.grid)


tester()'''





    