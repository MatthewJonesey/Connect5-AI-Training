import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import ctypes
import os
from copy import deepcopy

# Game constants
ROWS = 8
COLS = 10
INPUT_SIZE = ROWS * COLS * 3  # Board state (empty, player1, player2)
HIDDEN_SIZE = 128
OUTPUT_SIZE = COLS

class Connect5Neural(nn.Module):
    """Neural network for Connect 5 AI"""
    def __init__(self):
        super(Connect5Neural, self).__init__()
        self.fc1 = nn.Linear(INPUT_SIZE, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.fc3 = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)
        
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
            mask = torch.full((OUTPUT_SIZE,), float('-inf'))
            for move in valid_moves:
                mask[move] = 0
            output = output + mask
            
            # Return move with highest score
            return torch.argmax(output).item()

class Connect5Game:
    """Pure Python version for training (no GUI)"""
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
                
                self.current_player = 3 - self.current_player  # Switch 1<->2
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
        state[:, :, 0] = (self.board == 0).astype(float)  # Empty
        state[:, :, 1] = (self.board == player).astype(float)  # Current player
        state[:, :, 2] = (self.board == (3 - player)).astype(float)  # Opponent
        return state.flatten()

class EvolutionaryTrainer:
    """Evolutionary algorithm trainer"""
    def __init__(self, population_size=50, mutation_rate=0.2):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.population = [Connect5Neural() for _ in range(population_size)]
        
        # Initialize with Xavier/He initialization for better starting weights
        for agent in self.population:
            for param in agent.parameters():
                if len(param.shape) >= 2:  # Weights
                    nn.init.xavier_uniform_(param)
                else:  # Biases
                    nn.init.zeros_(param)
        
        self.fitness = np.zeros(population_size)
        self.generation = 0
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.min_fitness_history = []
        
        # Keep historical best agents for comparison
        self.hall_of_fame = []
        self.hof_size = 5
        
    def evaluate_fitness(self, agent1_idx, agent2_idx, num_games=4):
        """Play games between two agents and return scores"""
        agent1 = self.population[agent1_idx]
        agent2 = self.population[agent2_idx]
        
        agent1.eval()
        agent2.eval()
        
        score1 = 0
        score2 = 0
        
        for game_num in range(num_games):
            game = Connect5Game()
            move_count = 0
            max_moves = ROWS * COLS
            
            # Alternate who goes first
            if game_num % 2 == 0:
                players = [agent1, agent2]
                player_ids = [1, 2]
            else:
                players = [agent2, agent1]
                player_ids = [2, 1]
            
            while not game.game_over and move_count < max_moves:
                valid_moves = game.get_valid_moves()
                if not valid_moves:
                    break
                
                current_agent_idx = 0 if game.current_player == player_ids[0] else 1
                current_agent = players[current_agent_idx]
                
                state = game.get_state(game.current_player)
                move = current_agent.get_move(state, valid_moves)
                
                if not game.make_move(move):
                    # Invalid move - penalize heavily
                    if current_agent_idx == 0:
                        score1 -= 10
                    else:
                        score2 -= 10
                    break
                
                move_count += 1
            
            # Award points based on outcome
            if game.winner == player_ids[0]:
                score1 += 10
                # Bonus for faster wins
                score1 += max(0, (max_moves - move_count) // 5)
            elif game.winner == player_ids[1]:
                score2 += 10
                score2 += max(0, (max_moves - move_count) // 5)
            else:
                # Draw - reward based on who filled more threatening positions
                score1 += 2
                score2 += 2
        
        return score1, score2
    
    def tournament_selection(self, tournament_size=5):
        """Select parent using tournament selection"""
        indices = np.random.choice(self.population_size, tournament_size, replace=False)
        best_idx = indices[np.argmax(self.fitness[indices])]
        return best_idx
    
    def mutate(self, network):
        """Mutate network weights with adaptive mutation"""
        for param in network.parameters():
            # Standard mutation
            if np.random.random() < self.mutation_rate:
                noise = torch.randn_like(param) * 0.2  # Reduced from 0.5
                param.data += noise
            
            # Occasional larger mutation
            if np.random.random() < 0.03:
                noise = torch.randn_like(param) * 0.5
                param.data += noise
    
    def crossover(self, parent1_idx, parent2_idx):
        """Create child from two parents"""
        child = Connect5Neural()
        parent1 = self.population[parent1_idx]
        parent2 = self.population[parent2_idx]
        
        for child_param, parent1_param, parent2_param in zip(
            child.parameters(), parent1.parameters(), parent2.parameters()
        ):
            mask = torch.rand_like(child_param) > 0.5
            child_param.data = torch.where(mask, parent1_param.data, parent2_param.data)
        
        return child
    
    def evolve_generation(self):
        """Run one generation of evolution"""
        # Reset fitness
        self.fitness = np.zeros(self.population_size)
        
        # Evaluate all agents against random opponents
        for i in range(self.population_size):
            # Play against random opponents
            num_opponents = min(6, self.population_size - 1)
            opponents = np.random.choice(
                [j for j in range(self.population_size) if j != i], 
                num_opponents, 
                replace=False
            )
            
            for opponent in opponents:
                score1, score2 = self.evaluate_fitness(i, opponent, num_games=2)
                self.fitness[i] += score1
                self.fitness[opponent] += score2
        
        # Also evaluate against hall of fame (to measure absolute progress)
        if len(self.hall_of_fame) > 0:
            # Top 5 agents play against hall of fame
            top_indices = np.argsort(self.fitness)[-5:]
            for idx in top_indices:
                for hof_agent in self.hall_of_fame:
                    score = self._evaluate_vs_hof(self.population[idx], hof_agent)
                    self.fitness[idx] += score
        
        # Track statistics
        best_fitness = np.max(self.fitness)
        avg_fitness = np.mean(self.fitness)
        min_fitness = np.min(self.fitness)
        self.best_fitness_history.append(best_fitness)
        self.avg_fitness_history.append(avg_fitness)
        self.min_fitness_history.append(min_fitness)
        
        # Update hall of fame every 50 generations
        if self.generation % 50 == 0 and self.generation > 0:
            best_idx = np.argmax(self.fitness)
            if len(self.hall_of_fame) < self.hof_size:
                self.hall_of_fame.append(deepcopy(self.population[best_idx]))
            else:
                # Replace oldest
                self.hall_of_fame.pop(0)
                self.hall_of_fame.append(deepcopy(self.population[best_idx]))
        
        # Create new generation
        new_population = []
        
        # Elitism: keep top performers
        elite_count = max(4, self.population_size // 10)
        elite_indices = np.argsort(self.fitness)[-elite_count:]
        for idx in elite_indices:
            new_population.append(deepcopy(self.population[idx]))
        
        # Add fresh random agents for diversity (reduced frequency)
        if self.generation % 10 == 0:
            num_random = 2
            for _ in range(num_random):
                random_agent = Connect5Neural()
                for param in random_agent.parameters():
                    if len(param.shape) >= 2:
                        nn.init.xavier_uniform_(param)
                    else:
                        nn.init.zeros_(param)
                new_population.append(random_agent)
        
        # Fill rest with crossover and mutation
        while len(new_population) < self.population_size:
            parent1_idx = self.tournament_selection(tournament_size=5)
            parent2_idx = self.tournament_selection(tournament_size=5)
            
            child = self.crossover(parent1_idx, parent2_idx)
            self.mutate(child)
            new_population.append(child)
        
        self.population = new_population
        self.generation += 1
    
    def _evaluate_vs_hof(self, agent, hof_agent):
        """Evaluate agent against hall of fame member"""
        agent.eval()
        hof_agent.eval()
        
        score = 0
        for _ in range(2):
            game = Connect5Game()
            move_count = 0
            
            while not game.game_over and move_count < ROWS * COLS:
                valid_moves = game.get_valid_moves()
                if not valid_moves:
                    break
                
                if game.current_player == 1:
                    state = game.get_state(1)
                    move = agent.get_move(state, valid_moves)
                else:
                    state = game.get_state(2)
                    move = hof_agent.get_move(state, valid_moves)
                
                game.make_move(move)
                move_count += 1
            
            if game.winner == 1:
                score += 15  # Big bonus for beating historical best
            elif game.winner == 0:
                score += 3
        
        return score
    
    def get_best_agent(self):
        """Return the best performing agent"""
        best_idx = np.argmax(self.fitness)
        return self.population[best_idx], best_idx
    
    def visualize_network(self, agent_idx=None):
        """Visualize neural network structure"""
        if agent_idx is None:
            agent_idx = np.argmax(self.fitness)
        
        agent = self.population[agent_idx]
        
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        ax.set_title(f'Neural Network - Generation {self.generation} - Best Agent (Fitness: {self.fitness[agent_idx]:.2f})', 
                     fontsize=14, fontweight='bold')
        
        # Layer positions
        layer_sizes = [INPUT_SIZE, HIDDEN_SIZE, HIDDEN_SIZE, OUTPUT_SIZE]
        layer_names = ['Input\n(240)', 'Hidden 1\n(128)', 'Hidden 2\n(128)', 'Output\n(10)']
        x_positions = [1, 4, 6.5, 9]
        
        neuron_positions = []
        
        # Draw neurons
        for layer_idx, (size, x, name) in enumerate(zip(layer_sizes, x_positions, layer_names)):
            positions = []
            # Limit displayed neurons for input layer
            display_size = min(size, 30)
            y_spacing = 8 / max(display_size, 1)
            y_start = 5 - (display_size * y_spacing) / 2
            
            for i in range(display_size):
                y = y_start + i * y_spacing
                positions.append((x, y))
                
                circle = mpatches.Circle((x, y), 0.08, color='lightblue', ec='black', zorder=3)
                ax.add_patch(circle)
            
            # Add layer label
            ax.text(x, 0.5, name, ha='center', fontsize=10, fontweight='bold')
            neuron_positions.append(positions)
        
        # Draw connections with weights
        for layer_idx in range(len(layer_sizes) - 1):
            if layer_idx == 0:
                weight_matrix = agent.fc1.weight.data.cpu().numpy()
            elif layer_idx == 1:
                weight_matrix = agent.fc2.weight.data.cpu().numpy()
            else:
                weight_matrix = agent.fc3.weight.data.cpu().numpy()
            
            max_weight = np.max(np.abs(weight_matrix))
            
            # Sample connections to avoid overcrowding
            src_positions = neuron_positions[layer_idx]
            dst_positions = neuron_positions[layer_idx + 1]
            
            # Draw sample connections
            sample_size = min(20, len(src_positions))
            src_sample = np.linspace(0, len(src_positions) - 1, sample_size, dtype=int)
            
            for src_idx in src_sample:
                for dst_idx in range(min(len(dst_positions), 30)):
                    # Get weight
                    actual_src = src_idx if layer_idx > 0 else src_idx * (INPUT_SIZE // sample_size)
                    weight = weight_matrix[dst_idx, actual_src] if actual_src < weight_matrix.shape[1] else 0
                    
                    # Color based on weight
                    normalized_weight = weight / (max_weight + 1e-8)
                    if normalized_weight > 0:
                        color = (1, 1 - abs(normalized_weight), 1 - abs(normalized_weight))
                    else:
                        color = (1 - abs(normalized_weight), 1 - abs(normalized_weight), 1)
                    
                    alpha = min(abs(normalized_weight) * 0.7 + 0.1, 0.5)
                    
                    x1, y1 = src_positions[src_idx]
                    x2, y2 = dst_positions[dst_idx]
                    
                    ax.plot([x1, x2], [y1, y2], color=color, alpha=alpha, linewidth=0.5, zorder=1)
        
        plt.tight_layout()
        return fig
    
    def plot_progress(self):
        """Plot training progress"""
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(self.best_fitness_history, label='Best Fitness', linewidth=2, color='#2ecc71')
        ax.plot(self.avg_fitness_history, label='Average Fitness', linewidth=2, color='#3498db')
        ax.plot(self.min_fitness_history, label='Min Fitness', linewidth=1, color='#e74c3c', alpha=0.6)
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Fitness', fontsize=12)
        ax.set_title(f'Training Progress - Generation {self.generation}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

# Example usage
if __name__ == "__main__":
    import time
    import os
    
    # Create output directory
    os.makedirs('training_output', exist_ok=True)
    
    # Create trainer with optimized parameters
    trainer = EvolutionaryTrainer(population_size=50, mutation_rate=0.15)
    
    # Train for many generations
    num_generations = 10000
    
    start_time = time.time()
    
    for gen in range(num_generations):
        trainer.evolve_generation()
        
        # Save visualizations every 200 generations
        if (gen + 1) % 200 == 0:
            # Save network visualization
            fig = trainer.visualize_network()
            plt.savefig(f'training_output/network_gen_{trainer.generation:05d}.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            # Save progress plot
            fig = trainer.plot_progress()
            plt.savefig(f'training_output/progress_gen_{trainer.generation:05d}.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            # Save model checkpoint
            best_agent, best_idx = trainer.get_best_agent()
            torch.save(best_agent.state_dict(), f'training_output/best_model_gen_{trainer.generation:05d}.pth')
            
            # Calculate time stats
            elapsed = time.time() - start_time
            avg_time = elapsed / (gen + 1)
            remaining = avg_time * (num_generations - gen - 1)
            
            # Write status to file
            with open('training_output/status.txt', 'w') as f:
                f.write(f"Generation: {trainer.generation}\n")
                f.write(f"Best Fitness: {max(trainer.fitness):.2f}\n")
                f.write(f"Avg Fitness: {np.mean(trainer.fitness):.2f}\n")
                f.write(f"Min Fitness: {min(trainer.fitness):.2f}\n")
                f.write(f"Elapsed Time: {elapsed/60:.1f} min\n")
                f.write(f"Estimated Remaining: {remaining/60:.1f} min\n")
                f.write(f"Progress: {(gen+1)/num_generations*100:.1f}%\n")
    
    # Final save
    best_agent, best_idx = trainer.get_best_agent()
    
    # Save final network visualization
    fig = trainer.visualize_network()
    plt.savefig('training_output/final_network.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Save final progress plot
    fig = trainer.plot_progress()
    plt.savefig('training_output/final_progress.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Save best model state dict
    torch.save(best_agent.state_dict(), 'training_output/final_best_model.pth')
    
    # Save entire model (architecture + weights)
    torch.save(best_agent, 'training_output/final_complete_model.pth')
    
    # Save training metadata
    torch.save({
        'generation': trainer.generation,
        'model_state_dict': best_agent.state_dict(),
        'best_fitness': max(trainer.fitness),
        'avg_fitness': np.mean(trainer.fitness),
        'fitness_history': {
            'best': trainer.best_fitness_history,
            'avg': trainer.avg_fitness_history,
            'min': trainer.min_fitness_history
        },
        'population_size': trainer.population_size,
        'mutation_rate': trainer.mutation_rate
    }, 'training_output/final_checkpoint.pth')
    
    # Write final stats
    with open('training_output/final_stats.txt', 'w') as f:
        f.write(f"Training Complete!\n")
        f.write(f"=" * 50 + "\n")
        f.write(f"Total Generations: {trainer.generation}\n")
        f.write(f"Final Best Fitness: {max(trainer.fitness):.2f}\n")
        f.write(f"Final Avg Fitness: {np.mean(trainer.fitness):.2f}\n")
        f.write(f"Final Min Fitness: {min(trainer.fitness):.2f}\n")
        f.write(f"Total Training Time: {(time.time() - start_time)/60:.1f} min\n")
        f.write(f"\nSaved Models:\n")
        f.write(f"  - final_best_model.pth (state dict only)\n")
        f.write(f"  - final_complete_model.pth (full model)\n")
        f.write(f"  - final_checkpoint.pth (all training data)\n")