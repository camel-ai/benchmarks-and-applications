'''
This file initializes and runs the Gomoku game application. It creates instances of game logic and GUI components and launches the GUI main loop.
'''
from gomoku_game import GomokuGame
from gomoku_gui import GomokuGUI
def main():
    # Initialize game logic
    game = GomokuGame()
    # Initialize and run GUI
    app = GomokuGUI(game)
    app.run()
if __name__ == "__main__":
    main()