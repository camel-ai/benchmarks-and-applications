'''
This file contains the GomokuBoard class which encapsulates the board state and operations for Gomoku.
'''
class GomokuBoard:
    def __init__(self, size):
        '''
        Initialize the Gomoku board with a given size.
        '''
        self.size = size
        self.board = [[0] * size for _ in range(size)]
    def place_stone(self, x, y, player):
        '''
        Place a stone for the given player if the cell is empty.
        Args:
            x (int): The x-coordinate of the cell.
            y (int): The y-coordinate of the cell.
            player (int): The player number (1 or 2).
        Returns:
            bool: True if the stone was placed successfully, False otherwise.
        '''
        if 0 <= x < self.size and 0 <= y < self.size and self.board[y][x] == 0:
            self.board[y][x] = player
            return True
        return False
    def check_win(self, x, y, player):
        '''
        Check if the given player has won the game starting from the given position.
        Args:
            x (int): The x-coordinate of the last placed stone.
            y (int): The y-coordinate of the last placed stone.
            player (int): The player number (1 or 2).
        Returns:
            bool: True if the player wins, False otherwise.
        '''
        # Directions: horizontal, vertical, diagonal, reverse diagonal
        directions = [(1, 0), (0, 1), (1, 1), (-1, 1)]
        for dx, dy in directions:
            count = 1
            for dir in [1, -1]:
                nx, ny = x + dir * dx, y + dir * dy
                while 0 <= nx < self.size and 0 <= ny < self.size and self.board[ny][nx] == player:
                    count += 1
                    nx += dir * dx
                    ny += dir * dy
                if count >= 5:
                    return True
        return False