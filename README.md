# Frozen Lake - Reinforcement Learning in C++

Q-Learning and Deep Q-Learning implementations for the Frozen Lake problem, written entirely in C++ with no external dependencies.

## Environment

```
S  F  F  F
F  H  F  H
F  F  F  H
H  F  F  G
```

- **S** = Start, **F** = Frozen (safe), **H** = Hole (terminal), **G** = Goal (terminal)
- **Grid:** 4×4 (16 states), **Actions:** Up, Right, Down, Left
- Agent must navigate from S (state 0) to G (state 15) avoiding holes

## Implementations

### 1. Q-Learning (`frozen_lake_qlearning.cpp`)

Tabular Q-Learning with ε-greedy exploration.

| Parameter | Value |
|---|---|
| Learning Rate (α) | 0.1 |
| Discount Factor (γ) | 0.95 |
| Epsilon | 0.5 → 0.01 (decay 0.995) |
| Episodes | 1000 |
| Rewards | Goal: +100, Hole: -100, Step: -1 |

### 2. Deep Q-Learning (`frozen_lake_dqn.cpp`)

DQN with neural network built from scratch — no PyTorch, TensorFlow, or any ML library.

| Parameter | Value |
|---|---|
| Network | 16 → 32 (LeakyReLU) → 4 (Linear) |
| Optimizer | Adam (lr=0.001) |
| Loss | Huber Loss |
| Replay Buffer | 10,000 capacity |
| Batch Size | 32 |
| Target Network | Hard copy every 500 steps |
| Epsilon | 1.0 → 0.05 (decay 0.998) |
| Episodes | 5000 |
| Rewards | Goal: +10, Hole: -10, Step: -0.1 |

**Features:** Xavier weight init, gradient clipping, weight clamping, experience replay, target network

## Build & Run

```bash
# Q-Learning
g++ -o frozen_lake_qlearning frozen_lake_qlearning.cpp -std=c++17 -O2
./frozen_lake_qlearning

# Deep Q-Learning
g++ -o frozen_lake_dqn frozen_lake_dqn.cpp -std=c++17 -O2
./frozen_lake_dqn
```

## Results

| Metric | Q-Learning | DQN |
|---|---|---|
| Final Success Rate | ~98% | ~95% |
| Optimal Path Steps | 6 | 6 |
| Training Episodes | 1000 | 5000 |

Both agents learn to reach the goal in 6 steps while avoiding all holes.

## Output Files

- `training_results.csv` — Q-Learning episode rewards and success
- `q_table.csv` — Learned Q-table
- `dqn_training_results.csv` — DQN episode rewards and success
