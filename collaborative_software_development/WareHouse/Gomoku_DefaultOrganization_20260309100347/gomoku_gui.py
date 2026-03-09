'''
This file contains the GomokuGUI class that handles the graphical user interface for the Gomoku game, including drawing the board and handling user interactions.
'''
import tkinter as tk
from tkinter import messagebox
from gomoku_game import GomokuGame
class GomokuGUI:
    def __init__(self, game):
        '''
        Initialize the GUI with the Gomoku game instance.
        game -- GomokuGame instance, the game logic handler
        '''
        self.game = game
        self.root = tk.Tk()
        self.root.title("Gomoku")
        self.canvas_size = 600
        self.cell_size = self.canvas_size // self.game.board_size
        self.canvas = tk.Canvas(self.root, width=self.canvas_size, height=self.canvas_size)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.click_handler)
    def draw_board(self):
        '''Draw the Gomoku game grid.'''
        self.canvas.delete("all")
        for i in range(self.game.board_size):
            self.canvas.create_line(0, i*self.cell_size, self.canvas_size, i*self.cell_size)
            self.canvas.create_line(i*self.cell_size, 0, i*self.cell_size, self.canvas_size)
        for x in range(self.game.board_size):
            for y in range(self.game.board_size):
                if self.game.board[x][y] == 1:
                    self.draw_piece(x, y, "black")
                elif self.game.board[x][y] == -1:
                    self.draw_piece(x, y, "white")
    def draw_piece(self, x, y, color):
        '''Draw a piece on the board at position (x, y).'''
        self.canvas.create_oval(
            x * self.cell_size + 2,
            y * self.cell_size + 2,
            (x + 1) * self.cell_size - 2,
            (y + 1) * self.cell_size - 2,
            fill=color, outline=color
        )
    def click_handler(self, event):
        '''Handle click events for placing pieces on the board.'''
        x, y = event.x // self.cell_size, event.y // self.cell_size
        message = self.game.make_move(x, y)
        self.draw_board()
        if message:
            messagebox.showinfo("Game Over", message)
            self.game.reset()
            self.draw_board()
    def run(self):
        '''Run the application.''
        self.draw_board()
        self.root.mainloop()