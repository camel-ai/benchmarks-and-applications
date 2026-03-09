'''
This is the main file for the Gomoku application. It uses tkinter to create a GUI and manages the game logic.
'''
import tkinter as tk
from gomoku_board import GomokuBoard
class GomokuGame:
    def __init__(self, root, size=15):
        '''
        Initialize the Gomoku game with a given board size.
        '''
        self.root = root
        self.size = size
        self.board = GomokuBoard(size)
        self.current_player = 1
        self.init_ui()
    def init_ui(self):
        '''
        Initialize the user interface for the game.
        '''
        self.root.title("Gomoku Game")
        self.canvas = tk.Canvas(self.root, width=self.size*40, height=self.size*40, bg='white')
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.make_move)
        self.draw_grid()
    def draw_grid(self):
        '''
        Draw the grid lines for the Gomoku board.
        '''
        for i in range(self.size):
            self.canvas.create_line(20, 20 + i * 40, 20 + (self.size - 1) * 40, 20 + i * 40)
            self.canvas.create_line(20 + i * 40, 20, 20 + i * 40, 20 + (self.size - 1) * 40)
    def make_move(self, event):
        '''
        Handle the move when a player clicks on the board.
        '''
        x, y = event.x // 40, event.y // 40
        if self.board.place_stone(x, y, self.current_player):
            self.canvas.create_oval(5 + x * 40, 5 + y * 40, 35 + x * 40, 35 + y * 40, fill='black' if self.current_player == 1 else 'white')
            if self.board.check_win(x, y, self.current_player):
                self.show_message(f"Player {self.current_player} wins!")
            else:
                self.current_player = 3 - self.current_player
    def show_message(self, message):
        '''
        Display a message on the board when the game ends.
        '''
        self.canvas.unbind("<Button-1>")
        self.canvas.create_text(self.size * 20, self.size * 20, text=message, fill="red", font=('Arial', 24))
if __name__ == "__main__":
    root = tk.Tk()
    game = GomokuGame(root)
    root.mainloop()