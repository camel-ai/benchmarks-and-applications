'''
This module contains the GomokuGame class responsible for managing the game logic,
including drawing the board, handling player moves, and checking for a winner.
'''
import pygame
class GomokuGame:
    def __init__(self):
        self.board_size = 15
        self.cell_size = 40
        self.board = [[0] * self.board_size for _ in range(self.board_size)]
        self.current_player = 1
        self.game_over = False
    def draw_board(self, surface):
        # Draw the grid
        for x in range(self.board_size):
            pygame.draw.line(surface, (0, 0, 0), (x * self.cell_size, 0), (x * self.cell_size, self.board_size * self.cell_size))
            pygame.draw.line(surface, (0, 0, 0), (0, x * self.cell_size), (self.board_size * self.cell_size, x * self.cell_size))
        # Draw the pieces
        for x in range(self.board_size):
            for y in range(self.board_size):
                center = (x * self.cell_size + self.cell_size // 2, y * self.cell_size + self.cell_size // 2)
                if self.board[x][y] == 1:
                    pygame.draw.circle(surface, (0, 0, 0), center, self.cell_size // 2 - 2)
                elif self.board[x][y] == 2:
                    pygame.draw.circle(surface, (255, 0, 0), center, self.cell_size // 2 - 2)
    def handle_click(self, mouse_pos):
        x, y = mouse_pos[0] // self.cell_size, mouse_pos[1] // self.cell_size
        # Ensure the click is within board boundaries
        if 0 <= x < self.board_size and 0 <= y < self.board_size and self.board[x][y] == 0 and not self.game_over:
            self.board[x][y] = self.current_player
            if self.check_winner(x, y):
                print(f"Player {self.current_player} wins!")
                self.game_over = True
            self.current_player = 3 - self.current_player
    def check_winner(self, x, y):
        # Check all directions for 5 in a row
        return self.count_consecutive(x, y, 1, 0) >= 5 or \
               self.count_consecutive(x, y, 0, 1) >= 5 or \
               self.count_consecutive(x, y, 1, 1) >= 5 or \
               self.count_consecutive(x, y, 1, -1) >= 5
    def count_consecutive(self, x, y, dx, dy):
        consecutive_count = 1
        for sign in (-1, 1):
            nx, ny = x + dx * sign, y + dy * sign
            while 0 <= nx < self.board_size and 0 <= ny < self.board_size and self.board[nx][ny] == self.current_player:
                consecutive_count += 1
                nx += dx * sign
                ny += dy * sign
        return consecutive_count