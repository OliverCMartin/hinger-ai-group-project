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
HingerGUI class provides a multi screen tkinter gui for visualising and controlling the hinger game.
Displays a set up menu to configure human or ai players
Renders the 5x5 game board, player scores, turn indicator and highlights last move
Integrates optional camera panel with letter predictions displayed and a hold to confirm progress bar
for matches containing human player, otherwise disabled and game board is centered
Provides game over screen with final scores and quick rematch and menu buttons for navigation

'''

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk


class HingerGUI:

    def __init__ (self):
        # literally all of this has been moved elsewhere since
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

        self.menu_done = tk.BooleanVar(value=False)
        self.end_action = tk.StringVar(value="")

        self._build_menu()
        self._build_game()
        self._build_game_over()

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

    def close(self):
        try:
            self.closed = True
            self.menu_done.set(True)
            self.end_action.set("quit")
            self.root.destroy()
        except tk.TclError:
            pass
        #closes the window when the game is quit

    def _build_game(self):
        self.gameContainer = tk.Frame(self.root, bg="azure")

        self.gameFrame = tk.Frame(
            self.gameContainer,
            bg="azure"
        )
        self.gameFrame.pack(side="left", padx=20, pady=20)

        self.camFrame = tk.Frame(
            self.gameContainer,
            bg="azure"
        )
        self.camFrame.pack(side="right", fill="both", expand=True,
                            padx=20, pady=20)

        self.score1Label = tk.Label(
            self.gameFrame,
            text="Player 1: 0",
            font=("Arial", 32),
            bg="azure"
        )
        self.score1Label.grid(row=0, column=0, columnspan=2, pady=10)

        self.score2Label = tk.Label(
            self.gameFrame,
            text="Player 2: 0",
            font=("Arial", 32),
            bg="azure"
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
            font=("Arial", 48, "bold"),
            bg="azure"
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
            maximum=1500 #guess 1500ms for 1.5s timer
        )
        self.progress.pack(pady=10)

        self.camLabel = tk.Label(
            self.camFrame,
            bg="black",
        )
        self.camLabel.pack(pady=10)


    def show_game(self, show_camera=True):
            self.menuFrame.pack_forget()
            self.gameOverFrame.pack_forget()

            self.gameFrame.pack_forget()
            self.camFrame.pack_forget()

            if show_camera:
                self.gameFrame.pack(side="left", padx=20, pady=20)
                self.camFrame.pack(side="right", fill="both", expand=True, padx=20, pady=20)
            else:
                #if no camera center board
                self.gameFrame.pack(expand=True)

            self.gameContainer.pack(fill="both", expand=True)
            self.root.update()

    def _build_menu(self):
        #builds the menu ui!
        options = ["Human", "Minimax", "Alphabeta", "Monte Carlo"]

        self.menuFrame = tk.Frame(self.root, bg="azure")

        center_frame = tk.Frame(self.menuFrame, bg="azure")
        center_frame.place(relx=0.5, rely=0.5, anchor="center")

        title_label = tk.Label(
            center_frame,
            text="Hinger Setup",
            font=("Arial", 36, "bold"),
            bg="azure",
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 30))

        #player 1
        tk.Label(
            center_frame,
            text="Player 1",
            font=("Arial", 24),
            bg="azure",
        ).grid(row=1, column=0, padx=20, pady=(0, 10))

        self.p1_combo = ttk.Combobox(
            center_frame,
            values=options,
            state="readonly",
            font=("Arial", 18),
            width=14,
        )
        self.p1_combo.set("Human")
        self.p1_combo.grid(row=2, column=0, padx=20)

        #player 2
        tk.Label(
            center_frame,
            text="Player 2",
            font=("Arial", 24),
            bg="azure",
        ).grid(row=1, column=1, padx=20, pady=(0, 10))

        self.p2_combo = ttk.Combobox(
            center_frame,
            values=options,
            state="readonly",
            font=("Arial", 18),
            width=14,
        )
        self.p2_combo.set("Minimax")
        self.p2_combo.grid(row=2, column=1, padx=20)

        #play btn
        play_btn = tk.Button(
            center_frame,
            text="Play",
            font=("Arial", 24, "bold"),
            width=10,
            height=2,
            command=lambda: self.menu_done.set(True),
        )
        play_btn.grid(row=2, column=2, padx=30)

    def show_menu(self):
        #shows the menu!
        self.gameContainer.pack_forget()
        self.menuFrame.pack(fill="both", expand=True)
        self.menu_done.set(False)
        self.root.wait_variable(self.menu_done)

        if self.closed:
            return None

        self.menuFrame.pack_forget()
        return self.p1_combo.get(), self.p2_combo.get()

    def _build_game_over(self):
            self.gameOverFrame = tk.Frame(self.root, bg="azure")

            center_frame = tk.Frame(self.gameOverFrame, bg="azure")
            center_frame.place(relx=0.5, rely=0.5, anchor="center")

            self.winnerLabel = tk.Label(
                center_frame,
                text="",
                font=("Arial", 48, "bold"),
                bg="azure",
            )
            self.winnerLabel.grid(row=0, column=0, columnspan=2, pady=(0, 15))

            self.endScoreLabel = tk.Label(
                center_frame,
                text="",
                font=("Arial", 28),
                bg="azure",
            )
            self.endScoreLabel.grid(row=1, column=0, columnspan=2, pady=(0, 40))

            again_btn = tk.Button(
                center_frame,
                text="Again",
                font=("Arial", 24, "bold"),
                width=10,
                height=2,
                command=lambda: self.end_action.set("again"),
            )
            again_btn.grid(row=2, column=0, padx=20)

            menu_btn = tk.Button(
                center_frame,
                text="Menu",
                font=("Arial", 24, "bold"),
                width=10,
                height=2,
                command=lambda: self.end_action.set("menu"),
            )
            menu_btn.grid(row=2, column=1, padx=20)

    def show_winner(self, winner, score1, score2):
            title_text = "It's a Draw!" if winner == "Draw" else f"{winner} wins!"
            self.winnerLabel.config(text=title_text)
            self.endScoreLabel.config(text=f"END SCORE: {score1} - {score2}")

            self.gameContainer.pack_forget()
            self.gameOverFrame.pack(fill="both", expand=True)

            self.end_action.set("")
            self.root.wait_variable(self.end_action)

            if self.closed:
                return None

            action = self.end_action.get()
            self.gameOverFrame.pack_forget()

            return action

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
    #game UI
    #app.root.mainloop()

    #menu UI
    #print(app.show_menu())

    #gameover UI
    #print(app.show_winner())
