'''
This file contains a basic implementation of the Gomoku game using Python and Pygame for the graphical interface.
The game features a 15x15 board where two players can alternate placing stones (black and white) to try and connect
five in a row horizontally, vertically, or diagonally.
'''
import pygame
import sys
# Constants to define the dimensions and colors
BOARD_SIZE = 15
GRID_SIZE = 40
MARGIN = 20
WINDOW_SIZE = GRID_SIZE * BOARD_SIZE + MARGIN * 2
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)
class Player:
    def __init__(self, name, color):
        self.name = name
        self.color = color
class Board:
    def __init__(self, size):
        self.size = size
        self.grid = [[None for _ in range(size)] for _ in range(size)]
    def draw_board(self, screen):
        screen.fill(GRAY)
        for i in range(self.size):
            pygame.draw.line(screen, BLACK, (MARGIN, MARGIN + i * GRID_SIZE), (WINDOW_SIZE - MARGIN, MARGIN + i * GRID_SIZE), 2)
            pygame.draw.line(screen, BLACK, (MARGIN + i * GRID_SIZE, MARGIN), (MARGIN + i * GRID_SIZE, WINDOW_SIZE - MARGIN), 2)
        pygame.display.flip()
    def place_stone(self, x, y, player):
        if self.grid[y][x] is None:
            self.grid[y][x] = player.color
            return True
        return False
    def draw_stones(self, screen):
        for y in range(self.size):
            for x in range(self.size):
                if self.grid[y][x]:
                    pygame.draw.circle(screen, self.grid[y][x],
                                       (MARGIN + x * GRID_SIZE + GRID_SIZE // 2, MARGIN + y * GRID_SIZE + GRID_SIZE // 2),
                                       GRID_SIZE // 2 - 5)
        pygame.display.flip()
class Game:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption('Gomoku')
        self.board = Board(BOARD_SIZE)
        self.players = [Player("Black", BLACK), Player("White", WHITE)]
        self.current_player = 0
    def check_win(self, x, y, color):
        def count_consecutive(dx, dy):
            count = 0
            nx, ny = x + dx, y + dy
            while 0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE and self.board.grid[ny][nx] == color:
                count += 1
                nx, ny = nx + dx, ny + dy
            return count
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
        for dx, dy in directions:
            if count_consecutive(dx, dy) + count_consecutive(-dx, -dy) >= 4:
                return True
        return False
    def check_full(self):
        for row in self.board.grid:
            if None in row:
                return False
        return True
    def switch_player(self):
        self.current_player = (self.current_player + 1) % len(self.players)
    def run(self):
        self.board.draw_board(self.screen)
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    x = (event.pos[0] - MARGIN) // GRID_SIZE
                    y = (event.pos[1] - MARGIN) // GRID_SIZE
                    if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
                        if self.board.place_stone(x, y, self.players[self.current_player]):
                            self.board.draw_stones(self.screen)
                            if self.check_win(x, y, self.players[self.current_player].color):
                                print(f"{self.players[self.current_player].name} wins!")
                                running = False
                            elif self.check_full():
                                print("It's a draw!")
                                running = False
                            else:
                                self.switch_player()
        pygame.time.wait(3000)
if __name__ == "__main__":
    Game().run()