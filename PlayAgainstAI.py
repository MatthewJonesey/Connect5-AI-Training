import torch
import torch.nn as nn
import numpy as np
import os

# Game constants
ROWS = 8
COLS = 10

class Connect5Neural(nn.Module):
    """Neural network for Connect 5 AI"""
    def __init__(self):
        super(Connect5Neural, self).__init__()
        INPUT_SIZE = ROWS * COLS * 3
        HIDDEN_SIZE = 128
        OUTPUT_SIZE = COLS
        
        self.fc1 = nn.Linear(INPUT_SIZE, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.fc3 = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def get_move(self, board_state, valid_moves):
        """Get move from neural network"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(board_state).unsqueeze(0)
            output = self.forward(state_tensor).squeeze()
            
            # Mask invalid moves
            mask = torch.full((COLS,), float('-inf'))
            for move in valid_moves:
                mask[move] = 0
            output = output + mask
            
            # Return move with highest score
            return torch.argmax(output).item()

class Connect5Game:
    """Pure Python version for playing"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.board = np.zeros((ROWS, COLS), dtype=np.int32)
        self.current_player = 1
        self.winner = 0
        self.game_over = False
        self.move_count = 0
        
    def get_valid_moves(self):
        return [c for c in range(COLS) if self.board[0][c] == 0]
    
    def make_move(self, col):
        if col < 0 or col >= COLS or self.board[0][col] != 0 or self.game_over:
            return False
        
        # Drop piece
        for row in range(ROWS - 1, -1, -1):
            if self.board[row][col] == 0:
                self.board[row][col] = self.current_player
                self.move_count += 1
                
                # Check win
                if self._check_win(row, col):
                    self.winner = self.current_player
                    self.game_over = True
                elif self.move_count >= ROWS * COLS:
                    self.game_over = True
                
                self.current_player = 3 - self.current_player
                return True
        
        return False
    
    def _check_win(self, row, col):
        player = self.board[row][col]
        
        # Horizontal
        count = 1
        for c in range(col - 1, -1, -1):
            if self.board[row][c] == player:
                count += 1
            else:
                break
        for c in range(col + 1, COLS):
            if self.board[row][c] == player:
                count += 1
            else:
                break
        if count >= 5:
            return True
        
        # Vertical
        count = 1
        for r in range(row - 1, -1, -1):
            if self.board[r][col] == player:
                count += 1
            else:
                break
        for r in range(row + 1, ROWS):
            if self.board[r][col] == player:
                count += 1
            else:
                break
        if count >= 5:
            return True
        
        # Diagonal \
        count = 1
        r, c = row - 1, col - 1
        while r >= 0 and c >= 0 and self.board[r][c] == player:
            count += 1
            r -= 1
            c -= 1
        r, c = row + 1, col + 1
        while r < ROWS and c < COLS and self.board[r][c] == player:
            count += 1
            r += 1
            c += 1
        if count >= 5:
            return True
        
        # Diagonal /
        count = 1
        r, c = row - 1, col + 1
        while r >= 0 and c < COLS and self.board[r][c] == player:
            count += 1
            r -= 1
            c += 1
        r, c = row + 1, col - 1
        while r < ROWS and c >= 0 and self.board[r][c] == player:
            count += 1
            r += 1
            c -= 1
        if count >= 5:
            return True
        
        return False
    
    def get_state(self, player):
        """Convert board to neural network input"""
        state = np.zeros((ROWS, COLS, 3))
        state[:, :, 0] = (self.board == 0).astype(float)
        state[:, :, 1] = (self.board == player).astype(float)
        state[:, :, 2] = (self.board == (3 - player)).astype(float)
        return state.flatten()
    
    def display_board(self):
        """Display the board in ASCII"""
        print("\n  ", end="")
        for c in range(COLS):
            print(f"{c} ", end="")
        print()
        
        print(" +" + "--" * COLS + "+")
        
        for row in range(ROWS):
            print(" |", end="")
            for col in range(COLS):
                if self.board[row][col] == 0:
                    print(". ", end="")
                elif self.board[row][col] == 1:
                    print("X ", end="")
                else:
                    print("O ", end="")
            print("|")
        
        print(" +" + "--" * COLS + "+")

def load_ai(model_path):
    """Load trained AI model"""
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("Using random AI instead.")
        return None
    
    try:
        ai = Connect5Neural()
        
        # Try loading different formats
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        
        if isinstance(checkpoint, dict):
            # It's a checkpoint with metadata
            if 'model_state_dict' in checkpoint:
                ai.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                ai.load_state_dict(checkpoint['state_dict'])
            else:
                ai.load_state_dict(checkpoint)
        else:
            # It's just the state dict or complete model
            try:
                ai.load_state_dict(checkpoint)
            except:
                ai = checkpoint
        
        ai.eval()
        print(f"Successfully loaded AI from {model_path}")
        return ai
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Using random AI instead.")
        return None

def random_move(game):
    """Random AI fallback"""
    valid_moves = game.get_valid_moves()
    if valid_moves:
        return np.random.choice(valid_moves)
    return -1

def main():
    print("=" * 50)
    print("         CONNECT 5 - Play vs AI")
    print("=" * 50)
    print("\nGoal: Connect 5 pieces in a row")
    print("(horizontal, vertical, or diagonal)")
    print("\nYou are 'X', AI is 'O'\n")
    
    # Try to load AI model
    model_paths = [
        'training_output/final_best_model.pth',
        'training_output/final_complete_model.pth',
        'training_output/final_checkpoint.pth',
        'final_best_model.pth',
        'best_model.pth'
    ]
    
    ai = None
    for path in model_paths:
        if os.path.exists(path):
            ai = load_ai(path)
            if ai is not None:
                break
    
    if ai is None:
        print("\nNo trained model found. AI will play randomly.")
        print("Train a model first using Connect5.py\n")
    
    # Ask who goes first
    while True:
        choice = input("\nWho goes first? (1=You, 2=AI): ").strip()
        if choice in ['1', '2']:
            break
        print("Invalid choice. Please enter 1 or 2.")
    
    human_first = (choice == '1')
    human_player = 1 if human_first else 2
    ai_player = 2 if human_first else 1
    
    game = Connect5Game()
    game.display_board()
    
    while not game.game_over:
        if game.current_player == human_player:
            # Human turn
            print("\nYour turn (X)!")
            valid_moves = game.get_valid_moves()
            print(f"Valid columns: {valid_moves}")
            
            while True:
                try:
                    col = int(input(f"Enter column (0-{COLS-1}): "))
                    if col in valid_moves:
                        break
                    print("Invalid column! Choose from valid columns.")
                except ValueError:
                    print("Please enter a number.")
            
            game.make_move(col)
            
        else:
            # AI turn
            print("\nAI's turn (O)...")
            
            if ai is not None:
                state = game.get_state(game.current_player)
                valid_moves = game.get_valid_moves()
                col = ai.get_move(state, valid_moves)
            else:
                col = random_move(game)
            
            game.make_move(col)
            print(f"AI played column {col}")
        
        game.display_board()
    
    # Game over
    print("\n" + "=" * 50)
    if game.winner == human_player:
        print("      CONGRATULATIONS! YOU WIN!")
    elif game.winner == ai_player:
        print("      AI WINS! Better luck next time.")
    else:
        print("      DRAW! The board is full.")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    main()