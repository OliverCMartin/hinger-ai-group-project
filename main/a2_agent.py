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
        #check if state is terminal

        if depth == 1:
            return score_diff

        
        moves = state.successorsWithMoves()


        if isMaximising:
            best = -1000000
            for mv in moves:
                print(mv[2])
                child = copy.deepcopy(mv[1])
                child_score = score_diff + mv[2]
                best = max(best, self.minimax(child, depth+1, False, child_score))

            return best

        else:
            best = 1000000
            for mv in moves:
                child = copy.deepcopy(mv[1])
                child_score = score_diff - mv[2]
                best = min(best, self.minimax(child, depth+1, True, child_score))

            return best


    def alphabeta(self, state):

        return


    def next_move(self, state, mode):
        bestScore = -1000000
        bestMove = ()

        originalState = state
        moves = state.successorsWithMoves()

        for mv in moves:
            print(mv)
            child = copy.deepcopy(mv[1])
            endScore = self.minimax(child, 0, True, mv[2])
            state = originalState

            print(endScore)

            if endScore > bestScore:
                bestScore = endScore
                bestMove = mv[0]

        return bestMove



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

    print(sa.grid)


tester()





    