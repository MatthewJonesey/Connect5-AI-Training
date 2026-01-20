#include <iostream>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>

const int ROWS = 8;
const int COLS = 10;
const int CONNECT = 5;

class Connect5 {
private:
    int board[ROWS][COLS];
    int currentPlayer;
    int winner;
    bool gameOver;
    
public:
    Connect5() {
        reset();
    }
    
    void reset() {
        std::memset(board, 0, sizeof(board));
        currentPlayer = 1;
        winner = 0;
        gameOver = false;
    }
    
    bool isValidMove(int col) const {
        return col >= 0 && col < COLS && board[0][col] == 0;
    }
    
    int makeMove(int col) {
        if (!isValidMove(col) || gameOver) return -1;
        
        for (int row = ROWS - 1; row >= 0; row--) {
            if (board[row][col] == 0) {
                board[row][col] = currentPlayer;
                
                if (checkWin(row, col)) {
                    winner = currentPlayer;
                    gameOver = true;
                }
                
                currentPlayer = (currentPlayer == 1) ? 2 : 1;
                return row;
            }
        }
        return -1;
    }
    
    bool checkWin(int row, int col) const {
        int player = board[row][col];
        
        // Check horizontal
        int count = 1;
        for (int c = col - 1; c >= 0 && board[row][c] == player; c--) count++;
        for (int c = col + 1; c < COLS && board[row][c] == player; c++) count++;
        if (count >= CONNECT) return true;
        
        // Check vertical
        count = 1;
        for (int r = row - 1; r >= 0 && board[r][col] == player; r--) count++;
        for (int r = row + 1; r < ROWS && board[r][col] == player; r++) count++;
        if (count >= CONNECT) return true;
        
        // Check diagonal (top-left to bottom-right)
        count = 1;
        for (int r = row - 1, c = col - 1; r >= 0 && c >= 0 && board[r][c] == player; r--, c--) count++;
        for (int r = row + 1, c = col + 1; r < ROWS && c < COLS && board[r][c] == player; r++, c++) count++;
        if (count >= CONNECT) return true;
        
        // Check diagonal (top-right to bottom-left)
        count = 1;
        for (int r = row - 1, c = col + 1; r >= 0 && c < COLS && board[r][c] == player; r--, c++) count++;
        for (int r = row + 1, c = col - 1; r < ROWS && c >= 0 && board[r][c] == player; r++, c--) count++;
        if (count >= CONNECT) return true;
        
        return false;
    }
    
    bool isFull() const {
        for (int c = 0; c < COLS; c++) {
            if (board[0][c] == 0) return false;
        }
        return true;
    }
    
    int getCurrentPlayer() const { return currentPlayer; }
    int getWinner() const { return winner; }
    bool isGameOver() const { return gameOver || isFull(); }
    
    void getBoard(int* output) const {
        std::memcpy(output, board, sizeof(board));
    }
    
    int getCell(int row, int col) const {
        if (row >= 0 && row < ROWS && col >= 0 && col < COLS) {
            return board[row][col];
        }
        return -1;
    }
    
    void displayBoard() const {
        std::cout << "\n";
        std::cout << "  ";
        for (int c = 0; c < COLS; c++) {
            std::cout << c << " ";
        }
        std::cout << "\n";
        std::cout << " +";
        for (int c = 0; c < COLS; c++) {
            std::cout << "--";
        }
        std::cout << "+\n";
        
        for (int row = 0; row < ROWS; row++) {
            std::cout << " |";
            for (int col = 0; col < COLS; col++) {
                if (board[row][col] == 0) {
                    std::cout << ". ";
                } else if (board[row][col] == 1) {
                    std::cout << "X ";
                } else {
                    std::cout << "O ";
                }
            }
            std::cout << "|\n";
        }
        
        std::cout << " +";
        for (int c = 0; c < COLS; c++) {
            std::cout << "--";
        }
        std::cout << "+\n";
    }
    
    std::vector<float> getBoardState(int player) const {
        std::vector<float> state(ROWS * COLS * 3, 0.0f);
        
        for (int row = 0; row < ROWS; row++) {
            for (int col = 0; col < COLS; col++) {
                int idx = (row * COLS + col) * 3;
                if (board[row][col] == 0) {
                    state[idx] = 1.0f;  // Empty
                } else if (board[row][col] == player) {
                    state[idx + 1] = 1.0f;  // Current player
                } else {
                    state[idx + 2] = 1.0f;  // Opponent
                }
            }
        }
        
        return state;
    }
};

// Simple neural network interface for loading PyTorch model
class SimpleAI {
private:
    std::vector<std::vector<float>> weights1;  // 240 x 128
    std::vector<std::vector<float>> weights2;  // 128 x 128
    std::vector<std::vector<float>> weights3;  // 128 x 10
    std::vector<float> bias1;  // 128
    std::vector<float> bias2;  // 128
    std::vector<float> bias3;  // 10
    
    float relu(float x) const {
        return x > 0 ? x : 0;
    }
    
    std::vector<float> matmul(const std::vector<float>& input, 
                               const std::vector<std::vector<float>>& weights,
                               const std::vector<float>& bias) const {
        std::vector<float> output(bias.size(), 0.0f);
        
        for (size_t i = 0; i < output.size(); i++) {
            output[i] = bias[i];
            for (size_t j = 0; j < input.size(); j++) {
                output[i] += input[j] * weights[j][i];
            }
        }
        
        return output;
    }
    
public:
    bool useRandomAI;
    
    SimpleAI() : useRandomAI(true) {
        std::cout << "Warning: Neural network weights not loaded. Using random AI.\n";
    }
    
    int getMove(const Connect5& game) {
        std::vector<int> validMoves;
        for (int c = 0; c < COLS; c++) {
            if (game.isValidMove(c)) {
                validMoves.push_back(c);
            }
        }
        
        if (validMoves.empty()) return -1;
        
        if (useRandomAI) {
            return validMoves[std::rand() % validMoves.size()];
        }
        
        // Get board state
        std::vector<float> state = game.getBoardState(game.getCurrentPlayer());
        
        // Forward pass
        std::vector<float> hidden1 = matmul(state, weights1, bias1);
        for (float& val : hidden1) val = relu(val);
        
        std::vector<float> hidden2 = matmul(hidden1, weights2, bias2);
        for (float& val : hidden2) val = relu(val);
        
        std::vector<float> output = matmul(hidden2, weights3, bias3);
        
        // Mask invalid moves
        for (int c = 0; c < COLS; c++) {
            if (!game.isValidMove(c)) {
                output[c] = -1e9f;
            }
        }
        
        // Get best move
        int bestMove = 0;
        float bestScore = output[0];
        for (int c = 1; c < COLS; c++) {
            if (output[c] > bestScore) {
                bestScore = output[c];
                bestMove = c;
            }
        }
        
        return bestMove;
    }
};

// External C interface for Python (unchanged)
extern "C" {
    Connect5* Connect5_new() { return new Connect5(); }
    void Connect5_delete(Connect5* game) { delete game; }
    void Connect5_reset(Connect5* game) { game->reset(); }
    int Connect5_makeMove(Connect5* game, int col) { return game->makeMove(col); }
    bool Connect5_isValidMove(Connect5* game, int col) { return game->isValidMove(col); }
    int Connect5_getCurrentPlayer(Connect5* game) { return game->getCurrentPlayer(); }
    int Connect5_getWinner(Connect5* game) { return game->getWinner(); }
    bool Connect5_isGameOver(Connect5* game) { return game->isGameOver(); }
    void Connect5_getBoard(Connect5* game, int* output) { game->getBoard(output); }
    int Connect5_getCell(Connect5* game, int row, int col) { return game->getCell(row, col); }
}

int main() {
    std::srand(static_cast<unsigned>(std::time(0)));
    
    std::cout << "==============================================\n";
    std::cout << "         CONNECT 5 - Play vs AI\n";
    std::cout << "==============================================\n";
    std::cout << "\nGoal: Connect 5 pieces in a row (horizontal, vertical, or diagonal)\n";
    std::cout << "You are 'X', AI is 'O'\n\n";
    
    Connect5 game;
    SimpleAI ai;
    
    std::cout << "Who goes first?\n";
    std::cout << "1. Human (X)\n";
    std::cout << "2. AI (O)\n";
    std::cout << "Choice: ";
    
    int choice;
    std::cin >> choice;
    
    bool humanFirst = (choice == 1);
    int humanPlayer = humanFirst ? 1 : 2;
    int aiPlayer = humanFirst ? 2 : 1;
    
    std::cout << "\n";
    game.displayBoard();
    
    while (!game.isGameOver()) {
        if (game.getCurrentPlayer() == humanPlayer) {
            // Human turn
            std::cout << "\nYour turn (X)!\n";
            std::cout << "Enter column (0-" << (COLS-1) << "): ";
            
            int col;
            std::cin >> col;
            
            if (std::cin.fail()) {
                std::cin.clear();
                std::cin.ignore(10000, '\n');
                std::cout << "Invalid input! Please enter a number.\n";
                continue;
            }
            
            if (!game.isValidMove(col)) {
                std::cout << "Invalid move! Column is full or out of range.\n";
                continue;
            }
            
            game.makeMove(col);
            
        } else {
            // AI turn
            std::cout << "\nAI's turn (O)...\n";
            
            int col = ai.getMove(game);
            game.makeMove(col);
            
            std::cout << "AI played column " << col << "\n";
        }
        
        game.displayBoard();
    }
    
    std::cout << "\n==============================================\n";
    if (game.getWinner() == humanPlayer) {
        std::cout << "         CONGRATULATIONS! YOU WIN!\n";
    } else if (game.getWinner() == aiPlayer) {
        std::cout << "         AI WINS! Better luck next time.\n";
    } else {
        std::cout << "         DRAW! The board is full.\n";
    }
    std::cout << "==============================================\n\n";
    
    return 0;
}