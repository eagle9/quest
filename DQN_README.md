# 🎮 Deep Q-Network (DQN) for Atari Games

A complete implementation of DeepMind's groundbreaking **DQN algorithm** that learns to play Atari games from raw pixels!

**Paper:** [Human-level control through deep reinforcement learning (Nature, 2015)](https://www.nature.com/articles/nature14236)

---

## 🚀 What Makes This Special?

This implementation follows the **exact architecture and hyperparameters** from the DeepMind Nature paper:

✅ **Convolutional Neural Network** - Processes raw 84×84 pixel frames  
✅ **Experience Replay** - Stores and samples past experiences  
✅ **Target Network** - Stabilizes learning with periodic updates  
✅ **Frame Stacking** - Stacks 4 frames to capture motion  
✅ **Reward Clipping** - Clips rewards to [-1, 1] for stability  
✅ **Gradient Clipping** - Prevents exploding gradients  

---

## 📦 Installation

### 1. Install Dependencies

```bash
pip install -r requirements_dqn.txt
```

**Key libraries:**
- `torch` - Deep learning framework
- `gymnasium[atari]` - Atari game environments
- `opencv-python` - Frame preprocessing
- `numpy`, `matplotlib` - Numerical computing and visualization

### 2. Install Atari ROMs

```bash
# Accept Atari ROM license (required for legal reasons)
pip install gymnasium[accept-rom-license]
```

---

## 🎯 Quick Start

### Train on Pong (Recommended First Game)

```bash
python dqn_atari.py
```

This will:
1. Train DQN agent on Pong for 1M steps (~2-4 hours on GPU)
2. Save checkpoints every 500 episodes
3. Print training progress every 100 episodes
4. Evaluate the final agent

### Expected Output

```
======================================================================
               TRAINING DQN ON ALE/Pong-v5
======================================================================

1. Environment Setup
   Game: ALE/Pong-v5
   Actions: 6
   Frame size: 210x160x3 → 84x84x4 (preprocessed)

2. Agent Configuration
   Device: cuda
   Network parameters: 1,686,022
   Learning rate: 0.00025
   Replay buffer size: 100,000
   Target update frequency: 10,000 steps

3. Starting Training
   Total episodes: 10000
   Max steps: 1,000,000
   Learning starts at: 50,000 steps
----------------------------------------------------------------------

Episode 100/10000
  Steps: 50,234 / 1,000,000
  Avg Reward (last 100): -20.5
  Episode Length: 502
  Epsilon: 0.950
  Replay Buffer: 50,234
  Time: 180.5s (278.3 steps/s)

... (training continues) ...

Episode 5000/10000
  Steps: 850,000 / 1,000,000
  Avg Reward (last 100): 15.2  ← Learning!
  Episode Length: 340
  Epsilon: 0.150
  Avg Loss: 0.0234
  Time: 7200.0s (118.1 steps/s)
```

---

## 🏗️ Architecture Deep Dive

### DQN Network Architecture

```
Input: 84×84×4 stacked grayscale frames
  ↓
Conv Layer 1: 32 filters, 8×8 kernel, stride 4, ReLU
  Output: 20×20×32
  ↓
Conv Layer 2: 64 filters, 4×4 kernel, stride 2, ReLU
  Output: 9×9×64
  ↓
Conv Layer 3: 64 filters, 3×3 kernel, stride 1, ReLU
  Output: 7×7×64
  ↓
Flatten: 7×7×64 = 3,136 units
  ↓
Fully Connected 1: 512 units, ReLU
  ↓
Fully Connected 2: n_actions units (Q-values)
  ↓
Output: Q(s, a) for each action
```

**Total Parameters:** ~1.68 million

### Frame Preprocessing Pipeline

```python
Raw Atari Frame (210×160×3 RGB)
  ↓ cv2.cvtColor(COLOR_RGB2GRAY)
Grayscale Frame (210×160×1)
  ↓ cv2.resize(84, 84)
Resized Frame (84×84×1)
  ↓ Stack 4 consecutive frames
Stacked State (84×84×4)
  ↓ Normalize to [0, 1]
Network Input (84×84×4)
```

**Why stack 4 frames?**
- Captures motion (ball velocity, paddle direction)
- Single frame = static snapshot (can't tell direction)
- 4 frames = temporal information

---

## 🧠 Key Components Explained

### 1. Experience Replay Buffer

**Problem:** Consecutive training samples are highly correlated  
**Solution:** Store experiences and sample randomly

```python
# Store experience
replay_buffer.push(state, action, reward, next_state, done)

# Sample random batch (breaks correlation)
batch = replay_buffer.sample(batch_size=32)

# Train on random past experiences
train_network(batch)
```

**Benefits:**
- Breaks temporal correlation
- Reuses experiences (sample efficiency)
- Reduces variance in updates

**Buffer Size:** 100,000 transitions (~400 MB RAM)

### 2. Target Network

**Problem:** Q-learning target keeps changing (chasing moving target)  
**Solution:** Use separate target network, update periodically

```python
# Policy network (updated every step)
Q_current = policy_net(state)

# Target network (updated every 10,000 steps)
Q_target = target_net(next_state)

# Stable target for learning
target = reward + gamma * max(Q_target)
```

**Update Frequency:** Every 10,000 steps (as in paper)

### 3. Epsilon-Greedy Exploration

```python
# Linear decay from 1.0 to 0.1 over 1M steps
epsilon = 1.0 - (0.9 * steps / 1,000,000)

if random() < epsilon:
    action = random_action()  # Explore
else:
    action = argmax(Q_values)  # Exploit
```

**Exploration Schedule:**
- Steps 0-50k: Fill replay buffer (100% random)
- Steps 50k-1M: Decay from 100% to 10% exploration
- Steps 1M+: 10% exploration (always explore a bit)

### 4. Reward Clipping

```python
# Clip all rewards to [-1, 1]
clipped_reward = np.clip(reward, -1, 1)
```

**Why?**
- Different Atari games have different reward scales
- Pong: -1 or +1
- Space Invaders: 10-200 points per alien
- Reward clipping allows same hyperparameters across all games

---

## 🎮 Supported Atari Games

### Recommended Games (Easier)

| Game | Actions | Difficulty | Expected Training Time |
|------|---------|------------|------------------------|
| **Pong** | 6 | Easy | 2-4 hours (1M steps) |
| **Breakout** | 4 | Medium | 4-8 hours (2M steps) |
| **Space Invaders** | 6 | Medium | 4-8 hours (2M steps) |

### Advanced Games (Harder)

| Game | Actions | Difficulty | Expected Training Time |
|------|---------|------------|------------------------|
| **Seaquest** | 18 | Hard | 10-20 hours (5M steps) |
| **Montezuma's Revenge** | 18 | Very Hard | Days (exploration problem) |
| **Qbert** | 6 | Hard | 8-16 hours (4M steps) |

### How to Change Game

```python
# In main() function:
agent = train_dqn(
    env_name='ALE/Breakout-v5',  # ← Change this
    n_episodes=10000,
    max_steps=2000000,  # 2M steps for harder games
    ...
)
```

**Available environments:**
- `ALE/Pong-v5`
- `ALE/Breakout-v5`
- `ALE/SpaceInvaders-v5`
- `ALE/Seaquest-v5`
- `ALE/MsPacman-v5`
- [Full list](https://gymnasium.farama.org/environments/atari/)

---

## ⚙️ Hyperparameters

Following DeepMind Nature 2015 paper:

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| **Learning Rate** | 0.00025 | Small for stable learning |
| **Discount Factor (γ)** | 0.99 | Value long-term rewards |
| **Replay Buffer Size** | 100,000 | Store recent experiences |
| **Batch Size** | 32 | Standard mini-batch |
| **Target Update Freq** | 10,000 | Update target network |
| **Learning Starts** | 50,000 | Fill buffer before training |
| **Epsilon Start** | 1.0 | Full exploration initially |
| **Epsilon End** | 0.1 | Always explore 10% |
| **Epsilon Decay** | 1M steps | Linear decay |
| **Gradient Clip** | 10.0 | Prevent exploding gradients |
| **Optimizer** | Adam | Adaptive learning rate |

---

## 📊 Training Progress

### What to Expect

**Phase 1: Random Exploration (0-50k steps)**
```
Episode Reward: -21 (random policy)
Epsilon: 1.0 (100% exploration)
Status: Filling replay buffer
```

**Phase 2: Initial Learning (50k-300k steps)**
```
Episode Reward: -15 → -5 (improving)
Epsilon: 0.95 → 0.70
Status: Learning basic strategies
```

**Phase 3: Rapid Improvement (300k-700k steps)**
```
Episode Reward: -5 → +10 (major gains)
Epsilon: 0.70 → 0.30
Status: Mastering game mechanics
```

**Phase 4: Fine-tuning (700k-1M steps)**
```
Episode Reward: +10 → +18 (near-optimal)
Epsilon: 0.30 → 0.10
Status: Exploiting learned policy
```

### Pong-Specific Milestones

- **Reward = -21:** Random policy (always loses)
- **Reward = -10:** Starts hitting ball occasionally
- **Reward = 0:** Competitive with random opponent
- **Reward = +10:** Consistently wins games
- **Reward = +21:** Near-perfect play (wins every game)

---

## 💾 Model Checkpoints

### Automatic Saving

```python
# Saves every 500 episodes
dqn_ALE_Pong-v5_episode_500.pth
dqn_ALE_Pong-v5_episode_1000.pth
...
```

### Loading Checkpoint

```python
# Create agent
agent = DQNAgent(n_actions=6)

# Load saved weights
agent.load('dqn_ALE_Pong-v5_episode_5000.pth')

# Continue training or evaluate
evaluate_agent(agent, 'ALE/Pong-v5')
```

---

## 🔬 Implementation Details

### Key Differences from Q-Learning

| Aspect | Q-Learning (Taxi) | DQN (Atari) |
|--------|-------------------|-------------|
| **State Representation** | Index (0-499) | 84×84×4 pixels |
| **Q-Value Storage** | Table (3,000 entries) | Neural net (1.68M params) |
| **Memory** | 24 KB | ~400 MB (replay buffer) |
| **Update** | Single entry | Gradient descent |
| **Training Time** | 2 seconds | 2-4 hours |
| **Generalization** | None | Yes (similar states) |

### Computational Requirements

**Minimum:**
- CPU: Modern quad-core
- RAM: 8 GB
- Training time: ~12 hours for 1M steps

**Recommended:**
- GPU: NVIDIA GTX 1060 or better (6GB+ VRAM)
- RAM: 16 GB
- Training time: ~2-4 hours for 1M steps

**Check GPU availability:**
```python
import torch
print(torch.cuda.is_available())  # Should print True
print(torch.cuda.get_device_name(0))
```

---

## 🐛 Troubleshooting

### Issue: "Out of Memory" Error

```python
# Reduce replay buffer size
agent = DQNAgent(replay_buffer_size=50000)  # Default: 100000

# Or reduce batch size
agent = DQNAgent(batch_size=16)  # Default: 32
```

### Issue: "No module named 'gymnasium[atari]'"

```bash
# Install Atari environments
pip install "gymnasium[atari,accept-rom-license]"
```

### Issue: Training not improving

**Possible causes:**
1. **Not enough training:** Atari needs 1M+ steps
2. **Learning rate too high/low:** Try 0.0001 or 0.0005
3. **Target network update too frequent:** Keep at 10,000
4. **Reward clipping disabled:** Ensure rewards clipped to [-1, 1]

### Issue: High memory usage

```python
# Use smaller replay buffer
agent = DQNAgent(replay_buffer_size=10000)

# Or train with shorter episodes
train_dqn(max_steps=100000)  # For testing
```

---

## 📈 Monitoring Training

### Key Metrics to Watch

1. **Episode Reward:**
   - Should increase over time
   - Look for upward trend, not individual episodes

2. **Epsilon:**
   - Should decay from 1.0 to 0.1
   - Reaches 0.1 at 1M steps

3. **Loss:**
   - Should decrease initially, then stabilize
   - High loss = learning, low loss = converged

4. **Replay Buffer Size:**
   - Fills to 100,000 quickly
   - Then stays at capacity

### Expected Performance (Pong)

```
Steps      | Avg Reward | Epsilon | Status
-----------|------------|---------|------------------
0-50k      | -21        | 1.0     | Random
100k       | -18        | 0.9     | Slightly better
300k       | -10        | 0.7     | Learning
500k       | +5         | 0.5     | Competitive
1M         | +15        | 0.1     | Strong performance
```

---

## 🎓 Understanding the Code

### Main Components

```python
# 1. Network (CNN for processing frames)
class DQNNetwork(nn.Module):
    # 3 conv layers + 2 FC layers
    
# 2. Replay Buffer (store experiences)
class ReplayBuffer:
    # Store and sample transitions
    
# 3. Frame Processor (preprocess images)
class FrameProcessor:
    # Convert 210×160 RGB → 84×84×4 grayscale
    
# 4. Agent (orchestrates everything)
class DQNAgent:
    # Training loop, action selection, learning
```

### Training Loop

```python
for episode in episodes:
    state = reset_environment()
    
    while not done:
        # 1. Select action (ε-greedy)
        action = agent.select_action(state)
        
        # 2. Take action
        next_state, reward, done = env.step(action)
        
        # 3. Store in replay buffer
        replay_buffer.push(state, action, reward, next_state, done)
        
        # 4. Sample batch and train
        batch = replay_buffer.sample(32)
        loss = agent.train_step(batch)
        
        # 5. Update target network (every 10k steps)
        if steps % 10000 == 0:
            agent.update_target_network()
```

---

## 🚀 Next Steps

### Improvements to Try

1. **Double DQN** - Reduces overestimation bias
2. **Dueling DQN** - Separate value and advantage streams
3. **Prioritized Experience Replay** - Sample important transitions more
4. **Rainbow DQN** - Combines all improvements
5. **Distributional DQN** - Learn full distribution, not just mean

### Other Games

```python
# Try more challenging games
train_dqn(env_name='ALE/Breakout-v5')
train_dqn(env_name='ALE/SpaceInvaders-v5')
train_dqn(env_name='ALE/Seaquest-v5')
```

### Policy Gradient Methods

After mastering DQN, move to:
- **PPO** (Proximal Policy Optimization)
- **A3C** (Asynchronous Actor-Critic)
- **SAC** (Soft Actor-Critic)

---

## 📚 References

1. **Original DQN Paper:**  
   Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.

2. **Double DQN:**  
   van Hasselt et al. (2015). Deep Reinforcement Learning with Double Q-learning. AAAI.

3. **Dueling DQN:**  
   Wang et al. (2016). Dueling Network Architectures for Deep Reinforcement Learning. ICML.

4. **Rainbow:**  
   Hessel et al. (2018). Rainbow: Combining Improvements in Deep Reinforcement Learning. AAAI.

---

## 🎯 Summary

You've now implemented the **breakthrough algorithm** that started the deep RL revolution!

**What you learned:**
✅ How neural networks replace Q-tables  
✅ Why experience replay breaks correlation  
✅ Why target networks stabilize learning  
✅ How to process raw pixels for RL  
✅ How to train agents on complex games  

**The journey so far:**
```
Phase 1: MDP + Q-Learning (Taxi) → Model-free RL
Phase 2: DQN (Atari) → Deep RL with function approximation
Phase 3: PPO (Next!) → Policy gradient methods
```

You're now ready for state-of-the-art RL! 🚀

---

Happy Training! 🎮🤖

