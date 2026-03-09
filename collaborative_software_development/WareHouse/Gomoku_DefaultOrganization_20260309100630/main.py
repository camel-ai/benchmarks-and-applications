'''
This script initializes and runs the Gomoku game using Pygame.
It handles user inputs, updates the game state, and renders the graphics.
'''
import pygame
from gomoku_game import GomokuGame
def main_loop():
    pygame.init()
    # Set up the display
    screen = pygame.display.set_mode((600, 600))
    pygame.display.set_caption("Gomoku Game")
    # Create the Gomoku game instance
    game = GomokuGame()
    # Main game loop
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.MOUSEBUTTONDOWN and not game.game_over:
                game.handle_click(event.pos)
        # Draw everything
        screen.fill((255, 255, 255))
        game.draw_board(screen)
        pygame.display.flip()
    pygame.quit()
if __name__ == "__main__":
    main_loop()