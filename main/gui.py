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
HingerGUI class provides a GUI for easy visualisation of the game state.

'''

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk


class HingerGUI:

    def __init__ (self):
        # creates self.root = tk.Tk(), sets the title, builds left frame
        # (5x5 grid of tk.Labels, score labels, turn label)
        # and the right frame (one tk.Label for the webcam feed)
        # progress bar for webcam feed
        # & letter prediction! label \o/
        # call self.root.update()
        self.root = tk.Tk()
        self.root.title("Hinger Game")
        self.root.geometry("1920x1080")

        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.current_photo = None

        self.gameFrame = tk.Frame(
            self.root,
            bg="azure"
            )
        self.gameFrame.pack(side="left", padx=20, pady=20)

        self.camFrame = tk.Frame(
            self.root,
            bg="azure"
            )
        self.camFrame.pack(side="right", fill="both", expand=True,
                           padx=20, pady=20)

        self.score1Label = tk.Label(
            self.gameFrame,
            text="Player 1: 0", # should prob change these to reflect player type, as in Player, AI instead of player 1&2
            font=("Arial", 32)
        )
        self.score1Label.grid(row=0, column=0, columnspan=2, pady=10)

        self.score2Label = tk.Label(
            self.gameFrame,
            text="Player 2: 0",
            font=("Arial", 32)
        )
        self.score2Label.grid(row=0, column=3, columnspan=2, pady=10)

        self.cells = []

        for row in range(5):
            cellRow = []

            for col in range(5):
                cell = tk.Label(
                    self.gameFrame,
                    text="",
                    width=4,
                    height=2,
                    relief="solid",
                    borderwidth=5,
                    font=("Arial", 32),
                    bg="white"
                )

                cell.grid(row=row + 1, column=col, padx=5, pady=5)
                cellRow.append(cell)

            self.cells.append(cellRow)

        self.turnLabel = tk.Label(
            self.gameFrame,
            text="Player 1's turn",
            font=("Arial", 48, "bold")
        )

        self.turnLabel.grid(
            row=6,
            column=0,
            columnspan=5,
            pady=20
        )

        self.predictionLabel = tk.Label(
            self.camFrame,
            text = "Predicted Letter",
            font=("Arial", 32)
        )
        self.predictionLabel.pack(pady=10)

        self.progress = ttk.Progressbar(
            self.camFrame,
            orient="horizontal",
            length=400,
            mode="determinate",
            maximum=1500 #guess 1500ms for 1.5s timer??? change to 90 for 60hz monitor? 1.5*60=90
        )
        self.progress.pack(pady=10)

        self.camLabel = tk.Label(
            self.camFrame,
            bg="black",
        )
        self.camLabel.pack(pady=10)

    def update_board(self, state, score1, score2, turn_text, last_move=None):

        self.score1Label.config(text=f"Player 1: {score1}")
        self.score2Label.config(text=f"Player 2: {score2}")
        self.turnLabel.config(text=turn_text)

        for row in range(5):
            for col in range(5):

                if state.grid[row][col] > 0:

                    letter = chr(row * 5 + col + ord("A"))

                    self.cells[row][col].config(
                        text=letter,
                        bg="white"
                    )

                else:
                    self.cells[row][col].config(
                        text="",
                        bg="grey"
                    )

                if (row, col) == last_move:
                    self.cells[row][col].config(bg="lightblue")

        self.root.update()


    def update_camera(self, display_frame, prediction="", elapsed=0):
        if self.closed:
            return

        frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(frame)
        photo = ImageTk.PhotoImage(image=image, master=self.root)

        self.camLabel.config(image=photo)
        self.current_photo = photo

        self.predictionLabel.config(
            text=f"Predicted Letter: {prediction}"
        )

        self.progress["value"] = elapsed

        self.root.update()

        # takes display_frame straight from get_move in a3_advGame.py, converts it from BGR to RGB
        # -> ImageTk.PhotoImage, sets it on the webcam tk.Label, and calls self.root.update()

    def show_winner(self, winner, score1, score2):
        self.turnLabel.config(text=f"{winner} wins!\nFinal score: {score1} - {score2}")
        self.root.update()
        #updates tue turn/status label to display the winner and final score then calls self.root.update()

    def close(self):
        try:
            self.closed = True
            self.root.destroy()
        except tk.TclError:
            pass
        #closes the window when the game is quit


    #deprecated
    def test_board(self):

        #s ample board state
        test_state = [
            ["A", "B", "C", "D", "E"],
            ["F", "G", "H", "I", "J"],
            ["K", "L", "M", "N", "O"],
            ["P", "Q", "R", "S", "T"],
            ["U", "V", "W", "X", "Y"]
        ]

        for row in range(5):
            for col in range(5):

                self.cells[row][col].config(
                    text=test_state[row][col],
                    width=4,
                    height=2,
                    font=("Arial", 32),
                    bg="white"
                )

        # highlight a sample cell
        self.cells[2][2].config(bg="firebrick1")

        # change spacing between cells
        for row in range(5):
            for col in range(5):
                self.cells[row][col].grid(
                    padx=5,
                    pady=5
                )

        self.root.update()


if __name__ == "__main__":
    app = HingerGUI()
    app.root.mainloop()
