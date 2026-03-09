```
# Gomoku Game

Gomoku is a classic strategy board game, also known as "Five in a Row". It is a two-player game where players take turns placing their stones on a grid. The goal is to align five of their stones horizontally, vertically, or diagonally before their opponent does. 

This application is a basic Python implementation of Gomoku with a graphical user interface (GUI) built using `tkinter`.

---

## Main Functions of the Software

### 1. Interactive Gameplay
   - Players take turns clicking on the game board to place their stones.
   - One player uses black stones and the other uses white stones.
   - The game checks for a winning condition after each move.

### 2. Visual Display
   - The board is represented as a 15x15 grid.
   - Stones are displayed as filled circles on the board.

### 3. Victory Announcement
   - When a player wins by aligning five stones, a message is displayed on the game board indicating the winner.

---

## Installation Guide

To set up the Gomoku game on your system, follow these steps:

### Step 1: Install Python
Ensure you have Python (>=3.6) installed on your system. You can download it from [the official Python website](https://www.python.org/downloads/).

### Step 2: Install `tkinter`
`tkinter` is included by default in Python distributions. If it is not installed:
   - For Linux: Install via your package manager. For example:  
     ```bash
     sudo apt-get install python3-tk
     ```
   - For Windows/macOS: `tkinter` will be included with your Python installation.

### Step 3: Download the Code
1. Create a folder on your system for the Gomoku application.
2. Save the following two files into the folder:
   - `main.py` (main game logic and GUI)
   - `gomoku_board.py` (manages the board's internal state)

### Step 4: Run the Application
Navigate to the folder containing the files and run the game using the following command:
```bash
python main.py
```

---

## How to Play Gomoku

### Starting the Game
1. Run the application by executing the `main.py` file as described above.
2. A game window will open with a 15x15 grid displayed on the board.

### Game Rules
- The game involves two players:
  - Player 1 uses black stones.
  - Player 2 uses white stones.
- Players take turns clicking on grid intersections to place their stones.
- A player wins when they align **five stones** of their color in a row (horizontally, vertically, or diagonally).

### Game Controls
- **Mouse Click**: Click on an empty intersection on the grid to place a stone.
- **Victory Message**: A message will appear in the center of the board when a player wins.
- **Close Game**: To exit the game, simply close the game window.

### Example Walkthrough
- Launch the game.
- Player 1 clicks on the grid to place a black stone.
- Player 2 clicks to place a white stone.
- Both players alternate turns until one achieves five stones in a row.
- The game announces the winner.

---

## Technical Details

### File Overview
#### 1. `main.py`
   - Handles the game's graphical interface and player interactions.
   - Contains the game loop and victory announcement.

#### 2. `gomoku_board.py`
   - Implements the board's state and game logic.
   - Includes functions to place stones and check for a winning condition.

### Class Description
#### **`GomokuGame` Class (in `main.py`)**
- **`init_ui()`**: Sets up the game window and draws the board's grid.
- **`make_move(event)`**: Handles player moves based on mouse clicks.
- **`draw_grid()`**: Renders the board's 15x15 grid.
- **`show_message(message)`**: Displays the winner's message on the board.

#### **`GomokuBoard` Class (in `gomoku_board.py`)**
- **`place_stone(x, y, player)`**: Places a stone for a player if the cell is empty.
- **`check_win(x, y, player)`**: Checks if the current player has achieved five stones in a row.

---

## Future Improvements
- **AI Opponent**: Add support for single-player mode with an AI.
- **Custom Board Sizes**: Allow users to choose different board dimensions.
- **Enhanced Graphics**: Improve the visual appearance of the game.

Thank you for playing Gomoku! Enjoy this classic board gaming experience.
```