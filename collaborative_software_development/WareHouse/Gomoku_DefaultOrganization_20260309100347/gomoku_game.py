'''
This file contains the GomokuGame class which handles game logic, including board management, player moves, and win condition checks.
'''
class GomokuGame:
    def __init__(self, board_size=19):
        '''
        Initialize the Gomoku game logic with a specific board size.
        board_size -- integer, the size of the game board
        '''
        self.board_size = board_size
        self.board = [[0] * board_size for _ in range(board_size)]
        self.current_player = 1 # 1 for black, -1 for white
    def reset(self):
        '''Reset the game board and player to start a new game.'''
        self.board = [[0] * self.board_size for _ in range(self.board_size)]
        self.current_player = 1
    def make_move(self, x, y):
        '''
        Place a piece on the board for the current player at position (x, y).
        x, y -- integer, coordinates on the board
        '''
        if self.board[x][y] == 0:
            self.board[x][y] = self.current_player
            if self.check_winner(x, y):
                return f"Player {self.current_player} wins!"
            self.current_player *= -1
            return None
        else:
            return "Invalid move. Try again."
    def check_winner(self, x, y):
        '''
        Check if the current player wins after placing a piece on (x, y).
        x, y -- integer, coordinates on the board
        '''
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
        for dx, dy in directions:
            count = 1
            for d in [1, -1]:
                nx, ny = x + d*dx, y + d*dy
                while 0 <= nx < self.board_size and 0 <= ny < self.board_size and self.board[nx][ny] == self.current_player:
                    count += 1
                    nx += d*dx
                    ny += d*dy
                if count >= 5:
                    return True
        return False