# 🚕 Q-Learning for Taxi-v3

A complete implementation of **Q-Learning**, a model-free reinforcement learning algorithm, for the classic Taxi problem.

## 🎯 What's Different from MDP?

| MDP Solver (Value/Policy Iteration) | Q-Learning |
|-------------------------------------|------------|
| **Model-Based**: Needs P(s'\|s,a) | **Model-Free**: Learns from experience |
| Requires full environment model | Only needs (s, a, r, s') transitions |
| Computes optimal policy before acting | Learns while interacting |
| Synchronous updates (all states) | Asynchronous updates (visited states) |

## 🚀 Quick Start

```bash
# Run Q-Learning on Taxi-v3
python q_learning_taxi.py
```

**What it does:**
1. Creates Taxi-v3 environment (500 states, 6 actions)
2. Trains Q-Learning agent for 10,000 episodes
3. Evaluates learned policy
4. Generates visualizations
5. Demonstrates the learned behavior
6. Compares to random policy

**Output files:**
- `q_learning_training.png` - Learning curves and metrics
- `q_table_heatmap.png` - Q-table visualization

## 🧠 The Q-Learning Algorithm

### **Core Update Rule**

```python
Q(s,a) ← Q(s,a) + α[R + γ·max_a' Q(s',a') - Q(s,a)]
                   ↑_____________________________↑
                              TD Error
```

**Breaking it down:**
- `Q(s,a)`: Current Q-value for state s, action a
- `α` (alpha): Learning rate (0-1) - how much to update
- `R`: Immediate reward
- `γ` (gamma): Discount factor - how much we value future rewards
- `max_a' Q(s',a')`: Best possible value from next state
- `TD Error`: Difference between target and current estimate

### **Key Components**

#### 1. **Q-Table**
A lookup table storing Q-values for every (state, action) pair:

```python
Q-table shape: (500 states, 6 actions)
Q[state, action] = expected cumulative reward
```

#### 2. **Epsilon-Greedy Exploration**
Balances exploration (trying new things) vs exploitation (using what we know):

```python
if random() < epsilon:
    action = random_action()  # EXPLORE
else:
    action = argmax(Q[state])  # EXPLOIT
```

- Early training: High ε (explore a lot, e.g., ε=1.0)
- Late training: Low ε (exploit learned policy, e.g., ε=0.01)

#### 3. **Temporal Difference (TD) Learning**
Updates Q-values incrementally after each step (not after full episode):

```python
# Traditional: Wait until end to see total reward
# TD Learning: Update immediately based on estimate

target = reward + gamma * max(Q[next_state])  # Best case scenario
td_error = target - Q[state, action]           # How wrong were we?
Q[state, action] += learning_rate * td_error   # Move towards target
```

## 📊 The Taxi-v3 Environment

**State Space (500 states):**
- Taxi position: 5×5 grid (25 positions)
- Passenger location: 4 locations + in taxi (5 options)
- Destination: 4 locations
- Total: 25 × 5 × 4 = 500 states

**Action Space (6 actions):**
- 0: South (move down)
- 1: North (move up)
- 2: East (move right)
- 3: West (move left)
- 4: Pickup passenger
- 5: Dropoff passenger

**Rewards:**
- +20: Successful passenger delivery
- -10: Illegal pickup/dropoff attempt
- -1: Each time step (encourages efficiency)

**Goal:** Pick up passenger and deliver to correct destination in minimum steps.

## 🎓 Key Hyperparameters

### **Learning Rate (α)**
Controls how much each update changes Q-values:

```python
alpha = 0.1  # Standard choice
```

- α = 0: No learning (Q-values never change)
- α = 1: Immediate replacement (only trust latest experience)
- α = 0.1: Gradual learning (recommended)

### **Discount Factor (γ)**
How much we value future rewards:

```python
gamma = 0.99  # Value future almost as much as present
```

- γ = 0: Only care about immediate reward (myopic)
- γ = 0.99: Value long-term rewards (standard)
- γ = 1.0: All rewards equally important (can cause issues)

### **Epsilon Decay**
How exploration decreases over time:

```python
epsilon = 1.0        # Start: 100% exploration
epsilon_min = 0.01   # End: 1% exploration
epsilon_decay = 0.995  # Multiply epsilon each episode
```

**Example progression:**
```
Episode 1: ε = 1.000 (100% random)
Episode 100: ε = 0.606 (60% random)
Episode 500: ε = 0.082 (8% random)
Episode 1000: ε = 0.007 (0.7% random)
```

## 📈 Understanding the Visualizations

### **Learning Curve (Top-Left)**
- X-axis: Episode number
- Y-axis: Total reward
- **What to look for:**
  - Early: Low, noisy rewards (exploring randomly)
  - Middle: Increasing trend (finding good strategies)
  - Late: High, stable rewards (mastered the task)

### **Episode Length (Top-Right)**
- X-axis: Episode number
- Y-axis: Steps to complete episode
- **What to look for:**
  - Should **decrease** over time (finding shorter paths)
  - Shorter = more efficient policy

### **Evaluation Performance (Bottom-Left)**
- Performance with greedy policy (no exploration)
- Shows "true" learned policy quality
- Should increase and stabilize

### **Epsilon Decay (Bottom-Right)**
- Shows exploration rate over time
- Exponential decay from 1.0 to ~0.01

## 🔍 Code Structure

```python
class QLearningAgent:
    def __init__():           # Initialize Q-table and parameters
    def get_action():         # Epsilon-greedy action selection
    def update():             # Q-Learning update rule (TD learning)
    def decay_epsilon():      # Reduce exploration over time
    
def train_q_learning():       # Training loop
def evaluate_agent():         # Test learned policy
def visualize_training():     # Create plots
def demonstrate_learned_policy():  # Show agent in action
```

## 🎯 Expected Results

After training:
- **Learned Policy Reward**: ~7 to 9 (average)
- **Random Policy Reward**: ~-300 to -500
- **Improvement**: ~400%+
- **Success Rate**: ~90%+

## 💡 Experiments to Try

### 1. **Hyperparameter Tuning**

```python
# Try different learning rates
agent = QLearningAgent(learning_rate=0.5)  # Fast learning
agent = QLearningAgent(learning_rate=0.01)  # Slow learning

# Try different discount factors
agent = QLearningAgent(discount_factor=0.9)  # Less patient
agent = QLearningAgent(discount_factor=0.999)  # Very patient

# Try different epsilon decay
agent = QLearningAgent(epsilon_decay=0.99)  # Slower decay
agent = QLearningAgent(epsilon_decay=0.999)  # Very slow decay
```

### 2. **Compare Exploration Strategies**

```python
# Optimistic initialization (start Q-values high)
agent.q_table = np.ones((n_states, n_actions)) * 10

# Boltzmann exploration (softmax instead of epsilon-greedy)
# Temperature-based: high temp = more random
```

### 3. **Learning Curve Analysis**

```python
# How many episodes to converge?
# What's the optimal alpha?
# Does the agent overfit?
```

## 📚 Theory: Why Q-Learning Works

### **Bellman Optimality Equation**
Q-Learning converges to the optimal Q* that satisfies:

```
Q*(s,a) = E[R + γ·max_a' Q*(s',a')]
```

### **Off-Policy Learning**
- **Behavior Policy**: ε-greedy (what we do)
- **Target Policy**: Greedy (what we learn)

This allows us to explore while learning the optimal policy!

### **Convergence Guarantees**
Q-Learning converges to Q* if:
1. All state-action pairs visited infinitely often
2. Learning rate α decays appropriately
3. Step-size satisfies Robbins-Monro conditions

## 🆚 Q-Learning vs SARSA

| Q-Learning | SARSA |
|------------|-------|
| **Off-policy** | **On-policy** |
| Learns optimal policy | Learns policy it follows |
| `Q(s,a) ← ... max Q(s',a')` | `Q(s,a) ← ... Q(s',a')` |
| More aggressive | More conservative |
| Better final policy | Safer during learning |

## 🎓 Key Takeaways

1. **Model-Free**: Q-Learning doesn't need transition probabilities
2. **Experience-Based**: Learns from actual interactions
3. **Exploration-Exploitation**: Critical balance for effective learning
4. **TD Learning**: Updates values incrementally (not Monte Carlo)
5. **Off-Policy**: Can learn optimal policy while exploring

## 📖 Next Steps in Your RL Journey

✅ **Phase 1 Complete!** You now understand tabular RL.

**Ready for Phase 2?**
- Deep Q-Networks (DQN): Neural networks instead of Q-tables
- Experience Replay: Learn from past experiences
- Target Networks: Stabilize learning
- Environments: CartPole, Atari games

## 🐛 Troubleshooting

**Problem**: Agent not learning (flat learning curve)
- Solution: Increase learning rate, ensure epsilon decays properly

**Problem**: Learning is unstable (very noisy rewards)
- Solution: Decrease learning rate, slower epsilon decay

**Problem**: Agent gets stuck in local optimum
- Solution: Increase exploration (higher epsilon or slower decay)

---

Happy Learning! 🚀 You've mastered the fundamentals of RL!

