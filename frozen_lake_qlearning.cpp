#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <limits>

class FrozenLakeEnvironment {
private:
    const int ROWS = 4;
    const int COLS = 4;
    const int NUM_STATES = ROWS * COLS;
    const int NUM_ACTIONS = 4;  // Up, Right, Down, Left
    
    // State representation: 
    // 0 = Start, 1 = Goal, 2 = Hole, 3 = Frozen
    std::vector<std::vector<int>> grid;
    std::vector<int> terminal_states;  // Holes and goal
    
    int current_state;
    
public:
    FrozenLakeEnvironment() {
        initializeGrid();
        initializeTerminalStates();
        current_state = 0;  // Start at position (0,0) = state 0
    }
    
    void initializeGrid() {
        // Frozen Lake layout:
        // S = Start, F = Frozen, H = Hole, G = Goal
        // State numbering: row * 4 + col
        // 0  1  2  3
        // 4  5  6  7
        // 8  9  10 11
        // 12 13 14 15
        grid = {
            {0, 3, 3, 3},  // Row 0: S F F F (states 0,1,2,3)
            {3, 2, 3, 2},  // Row 1: F H F H (states 4,5,6,7)
            {3, 3, 3, 2},  // Row 2: F F F H (states 8,9,10,11)
            {2, 3, 3, 1}   // Row 3: H F F G (states 12,13,14,15)
        };
    }
    
    void initializeTerminalStates() {
        // Terminal states: Holes (5,7,11,12) and Goal (15)
        terminal_states = {5, 7, 11, 12, 15};
    }
    
    int getState() const { return current_state; }
    
    void reset() { current_state = 0; }
    
    // Returns: reward, and updates current_state
    int step(int action) {
        int row = current_state / COLS;
        int col = current_state % COLS;
        
        // Execute action
        switch(action) {
            case 0: row = std::max(0, row - 1); break;         // Up
            case 1: col = std::min(COLS - 1, col + 1); break;  // Right
            case 2: row = std::min(ROWS - 1, row + 1); break;  // Down
            case 3: col = std::max(0, col - 1); break;         // Left
        }
        
        int new_state = row * COLS + col;
        current_state = new_state;
        
        // Check if new position is a hole
        if (grid[row][col] == 2) {
            return -100;  // Penalty for falling into hole
        }
        
        // Check if reached goal
        if (grid[row][col] == 1) {
            return 100;  // Reward for reaching goal
        }
        
        return -1;  // Small negative reward for each step
    }
    
    bool isTerminal() const {
        return std::find(terminal_states.begin(), terminal_states.end(), current_state) 
               != terminal_states.end();
    }
    
    bool isHole() const {
        int row = current_state / COLS;
        int col = current_state % COLS;
        return grid[row][col] == 2;
    }
    
    bool isGoal() const {
        int row = current_state / COLS;
        int col = current_state % COLS;
        return grid[row][col] == 1;
    }
    
    void render() const {
        std::cout << "\nGrid Layout:\n";
        std::cout << "S = Start, F = Frozen, H = Hole, G = Goal, X = Agent\n";
        int agent_row = current_state / COLS;
        int agent_col = current_state % COLS;
        
        for (int i = 0; i < ROWS; i++) {
            for (int j = 0; j < COLS; j++) {
                if (agent_row == i && agent_col == j) {
                    std::cout << "X ";
                } else {
                    switch(grid[i][j]) {
                        case 0: std::cout << "S "; break;
                        case 1: std::cout << "G "; break;
                        case 2: std::cout << "H "; break;
                        case 3: std::cout << "F "; break;
                    }
                }
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }
    
    int getNumStates() const { return NUM_STATES; }
    int getNumActions() const { return NUM_ACTIONS; }
};

class QLearningAgent {
private:
    const double learning_rate = 0.1;
    const double discount_factor = 0.95;
    double epsilon;
    const double epsilon_decay = 0.995;
    const double epsilon_min = 0.01;
    
    std::vector<std::vector<double>> q_table;
    std::mt19937 rng;
    int num_actions;
    
public:
    QLearningAgent(int num_states, int num_actions) : num_actions(num_actions) {
        q_table.resize(num_states, std::vector<double>(num_actions, 0.0));
        epsilon = 0.5;  // Start with 50% exploration
        rng = std::mt19937(std::chrono::steady_clock::now().time_since_epoch().count());
    }
    
    int selectAction(int state) {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        
        if (dist(rng) < epsilon) {
            // Exploration: random action
            std::uniform_int_distribution<int> action_dist(0, num_actions - 1);
            return action_dist(rng);
        } else {
            // Exploitation: best action from Q-table
            double max_q = -std::numeric_limits<double>::infinity();
            int best_action = 0;
            
            for (int action = 0; action < num_actions; action++) {
                if (q_table[state][action] > max_q) {
                    max_q = q_table[state][action];
                    best_action = action;
                }
            }
            return best_action;
        }
    }
    
    void updateQValue(int state, int action, double reward, int next_state, bool terminal) {
        double max_future_q = 0.0;
        
        if (!terminal) {
            // Find maximum Q-value for next state
            max_future_q = -std::numeric_limits<double>::infinity();
            for (int a = 0; a < num_actions; a++) {
                if (q_table[next_state][a] > max_future_q) {
                    max_future_q = q_table[next_state][a];
                }
            }
        }
        
        // Q-Learning update rule
        double old_q = q_table[state][action];
        q_table[state][action] = old_q + learning_rate * 
            (reward + discount_factor * max_future_q - old_q);
    }
    
    void decayEpsilon() {
        epsilon = std::max(epsilon_min, epsilon * epsilon_decay);
    }
    
    double getEpsilon() const { return epsilon; }
    
    // Greedy action selection (no exploration) for demonstration
    int selectBestAction(int state) const {
        double max_q = -std::numeric_limits<double>::infinity();
        int best_action = 0;
        for (int action = 0; action < num_actions; action++) {
            if (q_table[state][action] > max_q) {
                max_q = q_table[state][action];
                best_action = action;
            }
        }
        return best_action;
    }
    
    void printQTable() const {
        std::cout << "\nQ-Table:\n";
        std::cout << std::setw(6) << "State" 
                  << std::setw(10) << "Up" 
                  << std::setw(10) << "Right" 
                  << std::setw(10) << "Down" 
                  << std::setw(10) << "Left" << "\n";
        std::cout << std::string(46, '-') << "\n";
        
        for (size_t i = 0; i < q_table.size(); i++) {
            std::cout << std::setw(6) << i 
                      << std::fixed << std::setprecision(3)
                      << std::setw(10) << q_table[i][0]
                      << std::setw(10) << q_table[i][1]
                      << std::setw(10) << q_table[i][2]
                      << std::setw(10) << q_table[i][3] << "\n";
        }
    }
    
    void saveQTable(const std::string& filename) const {
        std::ofstream file(filename);
        if (file.is_open()) {
            file << "State,Up,Right,Down,Left\n";
            for (size_t i = 0; i < q_table.size(); i++) {
                file << i;
                for (double value : q_table[i]) {
                    file << "," << value;
                }
                file << "\n";
            }
            file.close();
            std::cout << "Q-Table saved to " << filename << "\n";
        }
    }
};

class QLearningTrainer {
private:
    const int NUM_EPISODES = 1000;
    const int MAX_STEPS_PER_EPISODE = 100;
    
    std::vector<double> episode_rewards;
    std::vector<int> episode_successes;
    
public:
    void train(QLearningAgent& agent, FrozenLakeEnvironment& env) {
        std::cout << "Starting Q-Learning Training...\n";
        std::cout << "Episodes: " << NUM_EPISODES << "\n";
        std::cout << "Max steps per episode: " << MAX_STEPS_PER_EPISODE << "\n\n";
        
        for (int episode = 0; episode < NUM_EPISODES; episode++) {
            env.reset();
            double total_reward = 0.0;
            bool success = false;
            int steps = 0;
            
            while (steps < MAX_STEPS_PER_EPISODE && !env.isTerminal()) {
                int state = env.getState();
                int action = agent.selectAction(state);
                
                int reward = env.step(action);
                int next_state = env.getState();
                bool terminal = env.isTerminal();
                
                agent.updateQValue(state, action, reward, next_state, terminal);
                total_reward += reward;
                steps++;
                
                if (terminal) {
                    success = env.isGoal();
                    break;
                }
            }
            
            episode_rewards.push_back(total_reward);
            episode_successes.push_back(success ? 1 : 0);
            
            // Decay epsilon
            agent.decayEpsilon();
            
            // Print progress every 100 episodes
            if ((episode + 1) % 100 == 0) {
                double avg_reward = 0.0;
                double avg_success = 0.0;
                int window = std::min(100, episode + 1);
                
                for (int i = episode - window + 1; i <= episode; i++) {
                    avg_reward += episode_rewards[i];
                    avg_success += episode_successes[i];
                }
                avg_reward /= window;
                avg_success /= window;
                
                std::cout << "Episode " << std::setw(4) << (episode + 1) 
                          << ": Avg Reward = " << std::fixed << std::setprecision(2) 
                          << std::setw(8) << avg_reward 
                          << ", Success Rate = " << std::setprecision(1) 
                          << std::setw(5) << (avg_success * 100) << "%" 
                          << ", Epsilon = " << std::setprecision(3) 
                          << agent.getEpsilon() << "\n";
            }
        }
        
        std::cout << "\nTraining completed!\n";
    }
    
    void printFinalStats() const {
        std::cout << "\n=== Final Training Statistics ===\n";
        
        // Calculate stats for last 100 episodes
        int window = std::min(100, (int)episode_rewards.size());
        double final_avg_reward = 0.0;
        double final_success_rate = 0.0;
        
        for (size_t i = episode_rewards.size() - window; i < episode_rewards.size(); i++) {
            final_avg_reward += episode_rewards[i];
            final_success_rate += episode_successes[i];
        }
        final_avg_reward /= window;
        final_success_rate /= window;
        
        std::cout << "Last " << window << " episodes:\n";
        std::cout << "  Average Reward: " << std::fixed << std::setprecision(2) 
                  << final_avg_reward << "\n";
        std::cout << "  Success Rate: " << std::setprecision(1) 
                  << (final_success_rate * 100) << "%\n";
    }
    
    void saveResults(const std::string& filename) const {
        std::ofstream file(filename);
        if (file.is_open()) {
            file << "Episode,Reward,Success\n";
            for (size_t i = 0; i < episode_rewards.size(); i++) {
                file << (i + 1) << "," << episode_rewards[i] << "," 
                     << episode_successes[i] << "\n";
            }
            file.close();
            std::cout << "Training results saved to " << filename << "\n";
        }
    }
};

void runDemonstration(QLearningAgent& agent, FrozenLakeEnvironment& env) {
    std::cout << "\n=== Demonstration ===\n";
    std::cout << "Watching agent navigate using learned policy...\n";
    
    const char* action_names[] = {"Up", "Right", "Down", "Left"};
    
    env.reset();
    int steps = 0;
    const int max_demo_steps = 20;
    
    while (steps < max_demo_steps && !env.isTerminal()) {
        env.render();
        
        int state = env.getState();
        int action = agent.selectBestAction(state);  // Use greedy policy for demo
        
        std::cout << "Step " << (steps + 1) << ": State " << state 
                  << ", Action: " << action_names[action];
        
        int reward = env.step(action);
        std::cout << ", Reward: " << reward << "\n";
        steps++;
        
        if (env.isTerminal()) {
            env.render();
            if (env.isGoal()) {
                std::cout << "SUCCESS! Reached goal in " << steps << " steps.\n";
            } else {
                std::cout << "FAILED! Fell into hole.\n";
            }
            break;
        }
    }
    
    if (!env.isTerminal()) {
        std::cout << "Demo ended after " << steps << " steps (max reached).\n";
    }
}

int main() {
    std::cout << "========================================\n";
    std::cout << "   Frozen Lake - Q-Learning\n";
    std::cout << "========================================\n\n";
    
    // Create environment and agent
    FrozenLakeEnvironment env;
    QLearningAgent agent(env.getNumStates(), env.getNumActions());
    QLearningTrainer trainer;
    
    // Show initial grid
    std::cout << "Environment Layout:";
    env.render();
    
    // Train the agent
    trainer.train(agent, env);
    
    // Print final statistics
    trainer.printFinalStats();
    
    // Print Q-table
    agent.printQTable();
    
    // Save results
    trainer.saveResults("training_results.csv");
    agent.saveQTable("q_table.csv");
    
    // Demonstrate learned policy
    runDemonstration(agent, env);
    
    return 0;
}