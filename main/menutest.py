import tkinter as tk
from tkinter import ttk

OPTIONS = ["Human", "Minimax", "Alphabeta", "Alg 3"]


def build_menu_layout(parent):
    menu_frame = tk.Frame(parent, bg="azure")
    menu_frame.pack(fill="both", expand=True)

    center_frame = tk.Frame(menu_frame, bg="azure")
    center_frame.place(relx=0.5, rely=0.5, anchor="center")

    title_label = tk.Label(
        center_frame,
        text="Hinger - Menu",
        font=("Arial", 36, "bold"),
        bg="azure",
    )
    title_label.grid(row=0, column=0, columnspan=3, pady=(0, 30))

    p1_label = tk.Label(
        center_frame,
        text="Player 1",
        font=("Arial", 24),
        bg="azure",
    )
    p1_label.grid(row=1, column=0, padx=20, pady=(0, 10))

    p1_combo = ttk.Combobox(
        center_frame,
        values=OPTIONS,
        state="readonly",
        font=("Arial", 24),
        width=14,
    )
    p1_combo.set("Human")
    p1_combo.grid(row=2, column=0, padx=20)

    p2_label = tk.Label(
        center_frame,
        text="Player 2",
        font=("Arial", 24),
        bg="azure",
    )
    p2_label.grid(row=1, column=1, padx=20, pady=(0, 10))

    p2_combo = ttk.Combobox(
        center_frame,
        values=OPTIONS,
        state="readonly",
        font=("Arial", 24),
        width=14,
    )
    p2_combo.set("Minimax")
    p2_combo.grid(row=2, column=1, padx=20)

    play_btn = tk.Button(
        center_frame,
        text="play",
        font=("Arial", 24, "bold"),
        width=10,
        height=2,
    )
    play_btn.grid(row=2, column=2, padx=30)

    return menu_frame, p1_combo, p2_combo, play_btn


if __name__ == "__main__":
    root = tk.Tk()
    root.title("Menu Layout Test")
    root.geometry("1280x720")
    build_menu_layout(root)
    root.mainloop()
