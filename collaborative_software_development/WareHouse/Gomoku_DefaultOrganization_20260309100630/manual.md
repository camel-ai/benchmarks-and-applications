```markdown
# Gomoku Game User Manual

Welcome to Gomoku Game, an interactive strategy game built using Python and Pygame. This guide provides detailed instructions on the functionalities, installation of environment dependencies, and how to play the game.

---

## 🧩 Main Functions of the Software

The Gomoku Game application has been designed to provide a fun and interactive gaming experience. Here are the key features of the software:

- **Interactive Graphical User Interface (GUI):** The game uses Python's powerful Pygame library to render the game board and handle user interactions.
- **Game Logic Implementation:** Core game logic is implemented to ensure valid moves, alternating turns between players, and determining the winner.
- **Two-Player Competitive Mode:** The game allows two players to compete to create a row of five consecutive pieces either horizontally, vertically, or diagonally.
- **Real-Time Updates:** The game state updates dynamically as players take turns making moves.

---

## ⚙️ Installation Guide

To start playing the game, you need to prepare your Python environment and install required dependencies. Follow these steps:

### Step 1: Install Python
Make sure Python is installed on your system (preferably version 3.8 or later). You can download it [here](https://www.python.org/downloads/).

### Step 2: Install Required Dependencies
- Install the required Pygame library by running the following command in your terminal:
  ```
  pip install pygame
  ```

### Step 3: Download the Game Files
- You can download the game files (`main.py` and `gomoku_game.py`) from the provided repository or source. Ensure both files are placed in the same directory on your system.

---

## 🎮 How to Play

### Launching the Game
1. Open your terminal or command line interface.
2. Navigate to the directory containing `main.py` and `gomoku_game.py`.
3. Run the following command:
   ```
   python main.py
   ```

### Game Interface
- **Game Board:** Once the game launches, you'll see a 15x15 grid which represents the Gomoku board.
- **Pieces:** Player 1 uses black pieces while Player 2 uses red pieces.

### Gameplay Instructions
1. The game alternates turns between Player 1 (black pieces) and Player 2 (red pieces).
2. Players take turns clicking on the board to place their pieces. A valid placement must:
   - Be inside the board.
   - Be on a cell that is not already occupied.
3. The goal is to place five consecutive pieces in a row either:
   - Horizontally
   - Vertically
   - Diagonally
4. The game announces the winner once a player achieves five consecutive pieces. The winning message is displayed in the console.

### Ending the Game
- After the game is completed, you can close the application by clicking the "X" on the game window or pressing the application's quit button.

---

## 🌟 Tips & Strategies
- Position your pieces strategically to block your opponent from forming five in a row.
- Keep track of potential winning patterns both for yourself and for your opponent to plan your moves wisely.
- The game progresses through alternating turns, so think ahead and watch for diagonal opportunities.

---

## 📖 Additional Notes
- If any issue arises while installing the dependencies or running the game, ensure your Python environment is properly set up with the required dependencies.
- This version of the Gomoku game is basic. Advanced features such as AI opponent mode, score tracking, or custom board sizes can be added in future updates.

Enjoy playing Gomoku!
```