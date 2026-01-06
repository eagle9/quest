# 🤖 Reinforcement Learning Quest

A hands-on journey from RL basics to Deep Reinforcement Learning.

## 📚 What's Inside

### `mdp_exploration.py` - MDP Fundamentals
A comprehensive Python program that teaches Markov Decision Processes (MDPs) - the mathematical foundation of Reinforcement Learning.

**What you'll learn:**
- 🎯 **GridWorld Environment**: A simple but complete MDP implementation
- 📐 **Bellman Equations**: The recursive structure behind RL
- 🔄 **Value Iteration**: Finding optimal values by iterative improvement
- 🎲 **Policy Iteration**: Alternating between evaluation and improvement
- 📊 **Visualization**: See how algorithms converge and policies improve

## 🚀 Getting Started

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Run the MDP Exploration

```bash
python mdp_exploration.py
```

**What it does:**
1. Creates a 4x4 GridWorld with a goal and obstacles
2. Demonstrates Bellman Equations
3. Runs Value Iteration to find optimal policy
4. Runs Policy Iteration for comparison
5. Visualizes the optimal policy and convergence
6. Simulates an episode with the learned policy
7. Saves visualizations as PNG files

**Output files:**
- `mdp_optimal_policy.png` - Visual representation of the optimal policy
- `mdp_convergence.png` - How values converge during training

## 🎓 Key Concepts Explained

### Markov Decision Process (MDP)
An MDP consists of:
- **States (S)**: All possible situations (grid cells)
- **Actions (A)**: Possible moves (up, down, left, right)
- **Transition Dynamics P(s'|s,a)**: Probability of reaching state s' from state s taking action a
- **Reward Function R(s,a,s')**: Immediate reward for transitions
- **Discount Factor γ**: How much we value future rewards (0 < γ < 1)

### Bellman Equations

**Bellman Expectation Equation** (for a given policy π):
```
V^π(s) = Σ_a π(a|s) Σ_s' P(s'|s,a)[R(s,a,s') + γV^π(s')]
```
The value of a state is the expected sum of rewards following policy π.

**Bellman Optimality Equation**:
```
V*(s) = max_a Σ_s' P(s'|s,a)[R(s,a,s') + γV*(s')]
```
The optimal value is obtained by taking the best action at each state.

### Value Iteration Algorithm
1. Initialize V(s) = 0 for all states
2. Repeat until convergence:
   - For each state s: V(s) ← max_a Σ_s' P(s'|s,a)[R + γV(s')]
3. Extract policy: π(s) = argmax_a Σ_s' P(s'|s,a)[R + γV(s')]

### Policy Iteration Algorithm
1. Initialize random policy π
2. Repeat until policy stable:
   - **Policy Evaluation**: Compute V^π (solve Bellman expectation equation)
   - **Policy Improvement**: π(s) ← argmax_a Q^π(s,a)

## 🎯 Next Steps

After mastering MDPs, you're ready for:
1. **Q-Learning** (Phase 1): Learning without knowing transition dynamics
2. **Deep Q-Networks** (Phase 2): Using neural networks for large state spaces
3. **Policy Gradients & PPO** (Phase 3): Advanced algorithms for continuous actions

## 📖 Further Reading

- [Sutton & Barto: Reinforcement Learning Book](http://incompleteideas.net/book/the-book-2nd.html) - Chapters 3-4 cover MDPs
- [OpenAI Spinning Up](https://spinningup.openai.com/) - Great RL resource
- [Gymnasium Documentation](https://gymnasium.farama.org/) - Standard RL environments

## 🛠️ Customization

Want to experiment? Try modifying:
- Grid size: `GridWorld(size=(6, 6))`
- Discount factor: Change `gamma` (try 0.9, 0.99, 0.999)
- Rewards: Adjust `step_reward`, `goal_reward`, `obstacle_reward`
- Stochasticity: Change `prob_intended` (0.8 = 80% chance of intended direction)

Happy Learning! 🎓

