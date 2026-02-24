// Deep Q-Learning for Frozen Lake Problem
// Neural Network from scratch with Experience Replay and Target Network

#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <deque>
#include <numeric>
#include <tuple>


class DenseLayer {
private:
    int in_sz, out_sz;
    bool use_relu;

    std::vector<std::vector<double>> W;     // Weights
    std::vector<double> b;                   // Biases
    std::vector<double> input_cache;         // Cached input for backprop
    std::vector<double> pre_act;             // Pre-activation values

    // Adam optimizer state
    std::vector<std::vector<double>> mW, vW;
    std::vector<double> mb, vb;
    int t = 0;

    static constexpr double WEIGHT_CLIP = 5.0;
    static constexpr double GRAD_CLIP = 1.0;
    static constexpr double BETA1 = 0.9;
    static constexpr double BETA2 = 0.999;
    static constexpr double ADAM_EPS = 1e-8;

    static double clip(double val, double limit) {
        return std::max(-limit, std::min(limit, val));
    }

public:
    DenseLayer(int in, int out, bool relu, std::mt19937& rng)
        : in_sz(in), out_sz(out), use_relu(relu) {
        // Xavier uniform initialization
        double lim = std::sqrt(6.0 / (in + out));
        std::uniform_real_distribution<double> dist(-lim, lim);

        W.assign(out, std::vector<double>(in));
        b.assign(out, 0.0);
        mW.assign(out, std::vector<double>(in, 0.0));
        vW.assign(out, std::vector<double>(in, 0.0));
        mb.assign(out, 0.0);
        vb.assign(out, 0.0);

        for (int i = 0; i < out; i++)
            for (int j = 0; j < in; j++)
                W[i][j] = dist(rng);
    }

    // Forward pass
    std::vector<double> forward(const std::vector<double>& x) {
        input_cache = x;
        pre_act.resize(out_sz);
        std::vector<double> out(out_sz);

        for (int i = 0; i < out_sz; i++) {
            double sum = b[i];
            for (int j = 0; j < in_sz; j++)
                sum += W[i][j] * x[j];
            pre_act[i] = sum;
            // Leaky ReLU activation (or linear for output layer)
            out[i] = (use_relu && sum < 0) ? 0.01 * sum : sum;
        }
        return out;
    }

    // Backward pass with Adam weight update
    std::vector<double> backward(const std::vector<double>& dout, double lr) {
        t++;
        std::vector<double> dx(in_sz, 0.0);
        std::vector<double> delta = dout;

        // Leaky ReLU derivative
        if (use_relu) {
            for (int i = 0; i < out_sz; i++)
                if (pre_act[i] < 0) delta[i] *= 0.01;
        }

        // Input gradient for previous layer
        for (int j = 0; j < in_sz; j++)
            for (int i = 0; i < out_sz; i++)
                dx[j] += W[i][j] * delta[i];

        // Adam update for weights
        for (int i = 0; i < out_sz; i++) {
            for (int j = 0; j < in_sz; j++) {
                double g = clip(delta[i] * input_cache[j], GRAD_CLIP);
                mW[i][j] = BETA1 * mW[i][j] + (1.0 - BETA1) * g;
                vW[i][j] = BETA2 * vW[i][j] + (1.0 - BETA2) * g * g;
                double mhat = mW[i][j] / (1.0 - std::pow(BETA1, t));
                double vhat = vW[i][j] / (1.0 - std::pow(BETA2, t));
                W[i][j] -= lr * mhat / (std::sqrt(vhat) + ADAM_EPS);
                W[i][j] = clip(W[i][j], WEIGHT_CLIP);
            }
            // Adam update for bias
            double g = clip(delta[i], GRAD_CLIP);
            mb[i] = BETA1 * mb[i] + (1.0 - BETA1) * g;
            vb[i] = BETA2 * vb[i] + (1.0 - BETA2) * g * g;
            double mhat = mb[i] / (1.0 - std::pow(BETA1, t));
            double vhat = vb[i] / (1.0 - std::pow(BETA2, t));
            b[i] -= lr * mhat / (std::sqrt(vhat) + ADAM_EPS);
            b[i] = clip(b[i], WEIGHT_CLIP);
        }
        return dx;
    }

    // Copy weights from another layer (for target network)
    void copyFrom(const DenseLayer& o) { W = o.W; b = o.b; }
};


class QNetwork {
private:
    DenseLayer layer1, layer2;
    double lr;

public:
    QNetwork(int state_sz, int hidden_sz, int act_sz, double learning_rate, std::mt19937& rng)
        : layer1(state_sz, hidden_sz, true, rng),  // Hidden with Leaky ReLU
          layer2(hidden_sz, act_sz, false, rng),    // Output (linear)
          lr(learning_rate) {}

    // Forward pass: state -> Q-values for all actions
    std::vector<double> forward(const std::vector<double>& x) {
        return layer2.forward(layer1.forward(x));
    }

    // Train on single (state, action, td_error) using Huber loss gradient
    void train(const std::vector<double>& state, int action, double td_error) {
        // Huber loss gradient: clip TD error to [-1, 1]
        double grad = std::max(-1.0, std::min(1.0, td_error));

        // Re-run forward to populate layer caches
        forward(state);

        // Gradient only flows through the taken action's output
        std::vector<double> dout(4, 0.0);
        dout[action] = grad;

        // Backpropagate through layers
        auto dx = layer2.backward(dout, lr);
        layer1.backward(dx, lr);
    }

    void copyFrom(const QNetwork& o) {
        layer1.copyFrom(o.layer1);
        layer2.copyFrom(o.layer2);
    }
};


struct Experience {
    std::vector<double> state;
    int action;
    double reward;
    std::vector<double> next_state;
    bool done;
};

class ReplayBuffer {
    std::deque<Experience> buf;
    size_t cap;
    std::mt19937& rng;
public:
    ReplayBuffer(size_t capacity, std::mt19937& r) : cap(capacity), rng(r) {}

    void add(const Experience& e) {
        if (buf.size() >= cap) buf.pop_front();
        buf.push_back(e);
    }

    // Random sample of n experiences
    std::vector<Experience> sample(size_t n) {
        std::vector<size_t> idx(buf.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<Experience> batch;
        for (size_t i = 0; i < std::min(n, buf.size()); i++)
            batch.push_back(buf[idx[i]]);
        return batch;
    }

    size_t size() const { return buf.size(); }
};


class FrozenLake {
    static constexpr int SZ = 4;
    // 0=Start, 1=Goal, 2=Hole, 3=Frozen
    int grid[4][4] = {
        {0, 3, 3, 3},  // S F F F
        {3, 2, 3, 2},  // F H F H
        {3, 3, 3, 2},  // F F F H
        {2, 3, 3, 1}   // H F F G
    };
    int state = 0;

public:
    // One-hot encoded state (16 dimensions)
    std::vector<double> stateVec() const {
        std::vector<double> s(16, 0.0);
        s[state] = 1.0;
        return s;
    }

    int stateId() const { return state; }
    void reset() { state = 0; }

    // Step: returns {reward, done, reached_goal}
    std::tuple<double, bool, bool> step(int action) {
        int r = state / SZ, c = state % SZ;
        switch (action) {
            case 0: r = std::max(0, r - 1); break;      // Up
            case 1: c = std::min(SZ-1, c + 1); break;   // Right
            case 2: r = std::min(SZ-1, r + 1); break;   // Down
            case 3: c = std::max(0, c - 1); break;      // Left
        }
        state = r * SZ + c;

        if (grid[r][c] == 2) return {-10.0, true, false};  // Hole: large penalty
        if (grid[r][c] == 1) return { 10.0, true, true};   // Goal: large reward
        return {-0.1, false, false};                         // Step: small penalty
    }

    // Print grid with agent position
    void render() const {
        int ar = state / SZ, ac = state % SZ;
        for (int i = 0; i < SZ; i++) {
            for (int j = 0; j < SZ; j++) {
                if (i == ar && j == ac) std::cout << "X ";
                else std::cout << "SGHF"[grid[i][j]] << " ";
            }
            std::cout << "\n";
        }
    }
};


class DQNAgent {
    QNetwork qnet, tgt_net;
    ReplayBuffer buffer;
    std::mt19937& rng;

    // Hyperparameters
    double gamma       = 0.95;     // Discount factor (lower = faster credit propagation)
    double epsilon     = 1.0;      // Exploration rate
    double eps_decay   = 0.998;    // Epsilon decay per episode
    double eps_min     = 0.05;     // Minimum exploration
    size_t batch_size  = 32;       // Mini-batch size
    int step_count     = 0;
    int tgt_update     = 500;      // Hard target update interval

public:
    DQNAgent(std::mt19937& r)
        : qnet(16, 32, 4, 0.001, r),       // Online network (lr=0.001)
          tgt_net(16, 32, 4, 0.001, r),     // Target network
          buffer(10000, r), rng(r) {
        tgt_net.copyFrom(qnet);  // Sync initially
    }

    // Epsilon-greedy action selection
    int act(const std::vector<double>& s, bool greedy = false) {
        if (!greedy && std::uniform_real_distribution<>(0, 1)(rng) < epsilon)
            return std::uniform_int_distribution<>(0, 3)(rng);
        auto q = qnet.forward(s);
        return std::max_element(q.begin(), q.end()) - q.begin();
    }

    void store(const Experience& e) { buffer.add(e); }

    // Train on a mini-batch from replay buffer
    double learn() {
        if (buffer.size() < batch_size) return 0.0;

        auto batch = buffer.sample(batch_size);
        double total_loss = 0.0;

        for (auto& exp : batch) {
            // Compute target Q-value
            double target;
            if (exp.done) {
                target = exp.reward;
            } else {
                auto qn = tgt_net.forward(exp.next_state);
                target = exp.reward + gamma * *std::max_element(qn.begin(), qn.end());
            }

            // TD error = current Q - target Q
            auto qc = qnet.forward(exp.state);
            double td = qc[exp.action] - target;
            total_loss += std::min(td * td, 1.0);

            // Update network (NO batch_size division — each sample gets full gradient)
            qnet.train(exp.state, exp.action, td);
        }

        // Hard copy to target network periodically
        step_count++;
        if (step_count % tgt_update == 0)
            tgt_net.copyFrom(qnet);

        return total_loss / batch_size;
    }

    void decayEps() { epsilon = std::max(eps_min, epsilon * eps_decay); }
    double getEps() const { return epsilon; }

    // Get Q-values for a state (for display)
    std::vector<double> getQ(const std::vector<double>& s) {
        return qnet.forward(s);
    }
};


int main() {
    std::cout << "==============================================\n";
    std::cout << "   Frozen Lake - Deep Q-Learning\n";
    std::cout << "==============================================\n\n";

    std::mt19937 rng(42);
    FrozenLake env;
    DQNAgent agent(rng);

    // Display environment
    std::cout << "Environment:\n";
    env.render();
    std::cout << "S=Start, F=Frozen, H=Hole, G=Goal\n\n";



    // Training
    const int EPISODES = 5000;
    const int MAX_STEPS = 100;
    std::vector<double> all_rewards;
    std::vector<int> all_success;

    std::cout << "Starting DQN Training (" << EPISODES << " episodes)...\n\n";

    for (int ep = 0; ep < EPISODES; ep++) {
        env.reset();
        double ep_reward = 0.0;
        bool won = false;

        for (int s = 0; s < MAX_STEPS; s++) {
            auto sv = env.stateVec();
            int a = agent.act(sv);
            auto [r, done, goal] = env.step(a);
            auto nsv = env.stateVec();

            agent.store({sv, a, r, nsv, done});
            agent.learn();
            ep_reward += r;
            if (done) { won = goal; break; }
        }

        all_rewards.push_back(ep_reward);
        all_success.push_back(won ? 1 : 0);
        agent.decayEps();

        // Progress every 500 episodes
        if ((ep + 1) % 500 == 0) {
            int w = std::min(500, ep + 1);
            double avg_r = 0, avg_s = 0;
            for (int i = ep - w + 1; i <= ep; i++) {
                avg_r += all_rewards[i];
                avg_s += all_success[i];
            }
            std::cout << "Episode " << std::setw(5) << (ep + 1)
                      << " | Avg Reward: " << std::fixed << std::setprecision(3)
                      << std::setw(8) << avg_r / w
                      << " | Success: " << std::setprecision(1)
                      << std::setw(5) << (avg_s / w * 100) << "%"
                      << " | Epsilon: " << std::setprecision(4)
                      << agent.getEps() << "\n";
        }
    }

    // Final statistics
    std::cout << "\n=== Final Statistics (Last 500 Episodes) ===\n";
    double fr = 0, fs = 0;
    for (int i = EPISODES - 500; i < EPISODES; i++) {
        fr += all_rewards[i];
        fs += all_success[i];
    }
    std::cout << "Average Reward : " << std::fixed << std::setprecision(3) << fr / 500 << "\n";
    std::cout << "Success Rate   : " << std::setprecision(1) << (fs / 500 * 100) << "%\n";

    // Learned Q-values
    const char* act_names[] = {"Up", "Right", "Down", "Left"};
    std::cout << "\n=== Learned Q-Values (Neural Network Output) ===\n";
    std::cout << std::setw(6) << "State";
    for (int a = 0; a < 4; a++) std::cout << std::setw(10) << act_names[a];
    std::cout << "  Best\n" << std::string(56, '-') << "\n";

    for (int s = 0; s < 16; s++) {
        std::vector<double> sv(16, 0.0);
        sv[s] = 1.0;
        auto q = agent.getQ(sv);
        int best = std::max_element(q.begin(), q.end()) - q.begin();

        std::cout << std::setw(6) << s;
        for (int a = 0; a < 4; a++)
            std::cout << std::fixed << std::setprecision(3) << std::setw(10) << q[a];
        std::cout << "  " << act_names[best] << "\n";
    }

    // Save results
    std::ofstream f("dqn_training_results.csv");
    f << "Episode,Reward,Success\n";
    for (size_t i = 0; i < all_rewards.size(); i++)
        f << (i + 1) << "," << all_rewards[i] << "," << all_success[i] << "\n";
    f.close();
    std::cout << "\nResults saved to dqn_training_results.csv\n";

    // Demonstration
    std::cout << "\n=== Demonstration (Greedy Policy) ===\n";
    env.reset();
    std::cout << "Start:\n";
    env.render();

    bool demo_success = false;
    for (int step = 0; step < 20; step++) {
        auto sv = env.stateVec();
        auto q = agent.getQ(sv);
        int a = agent.act(sv, true);

        std::cout << "\nStep " << (step + 1) << ": State " << env.stateId()
                  << " | Q=[";
        for (int i = 0; i < 4; i++) {
            std::cout << std::fixed << std::setprecision(2) << q[i];
            if (i < 3) std::cout << ", ";
        }
        std::cout << "] -> " << act_names[a] << "\n";

        auto [r, done, goal] = env.step(a);
        env.render();

        if (done) {
            if (goal) {
                std::cout << "\nSUCCESS! Reached Goal in " << (step + 1) << " steps!\n";
                demo_success = true;
            } else {
                std::cout << "\nFAILED! Fell into a Hole.\n";
            }
            break;
        }
    }
    if (!demo_success) std::cout << "\nFAILED! Did not reach goal in 20 steps.\n";

    return 0;
}
