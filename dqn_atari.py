"""
Deep Q-Network (DQN) for Atari Games
=====================================
Implementation following the DeepMind Nature 2015 paper:
"Human-level control through deep reinforcement learning"

Key Features:
1. Convolutional Neural Network for processing raw pixels
2. Experience Replay Buffer for breaking correlation
3. Target Network for stable learning
4. Frame stacking and preprocessing
5. Epsilon-greedy exploration with decay
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gymnasium as gym
import ale_py
from collections import deque
import random
import time
from typing import Tuple, List, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

# Register Atari environments
gym.register_envs(ale_py)


class DQNNetwork(nn.Module):
    """
    Deep Q-Network Architecture (DeepMind Nature 2015)
    
    Input: 84x84x4 (4 stacked grayscale frames)
    
    Architecture:
    - Conv1: 32 filters, 8x8 kernel, stride 4, ReLU
    - Conv2: 64 filters, 4x4 kernel, stride 2, ReLU
    - Conv3: 64 filters, 3x3 kernel, stride 1, ReLU
    - FC1: 512 units, ReLU
    - Output: n_actions units (Q-values)
    """
    
    def __init__(self, n_actions: int, input_channels: int = 4):
        """
        Initialize DQN network.
        
        Args:
            n_actions: Number of possible actions
            input_channels: Number of stacked frames (default: 4)
        """
        super(DQNNetwork, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        # Calculate size after convolutions (for 84x84 input)
        conv_output_size = self._get_conv_output_size(input_channels)
        
        # Fully connected layers
        self.fc1 = nn.Linear(conv_output_size, 512)
        self.fc2 = nn.Linear(512, n_actions)
        
    def _get_conv_output_size(self, input_channels: int) -> int:
        """Calculate output size after convolutional layers."""
        # Create dummy input to calculate output size
        dummy_input = torch.zeros(1, input_channels, 84, 84)
        x = F.relu(self.conv1(dummy_input))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return int(np.prod(x.size()))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, 4, 84, 84)
            
        Returns:
            Q-values for each action (batch_size, n_actions)
        """
        # Normalize pixel values to [0, 1]
        x = x.float() / 255.0
        
        # Convolutional layers with ReLU
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # No activation on output (Q-values can be negative)
        
        return x


class ReplayBuffer:
    """
    Experience Replay Buffer for DQN.
    
    Stores transitions and samples random batches for training.
    This breaks temporal correlation and improves sample efficiency.
    """
    
    def __init__(self, capacity: int):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state (4, 84, 84)
            action: Action taken
            reward: Reward received
            next_state: Next state (4, 84, 84)
            done: Whether episode ended
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.uint8)
        )
    
    def __len__(self) -> int:
        """Return current size of buffer."""
        return len(self.buffer)


class FrameProcessor:
    """
    Preprocesses Atari frames following DeepMind approach.
    
    Steps:
    1. Convert to grayscale
    2. Resize to 84x84
    3. Stack 4 consecutive frames
    """
    
    def __init__(self, frame_stack: int = 4):
        """
        Initialize frame processor.
        
        Args:
            frame_stack: Number of frames to stack
        """
        self.frame_stack = frame_stack
        self.frames = deque(maxlen=frame_stack)
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame.
        
        Args:
            frame: Raw RGB frame from environment
            
        Returns:
            Processed grayscale 84x84 frame
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        
        # Resize to 84x84
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        
        return resized.astype(np.uint8)
    
    def reset(self, frame: np.ndarray) -> np.ndarray:
        """
        Reset frame stack with initial frame.
        
        Args:
            frame: Initial frame
            
        Returns:
            Stacked frames (4, 84, 84)
        """
        processed = self.process_frame(frame)
        
        # Fill stack with copies of first frame
        for _ in range(self.frame_stack):
            self.frames.append(processed)
        
        return np.array(self.frames)
    
    def step(self, frame: np.ndarray) -> np.ndarray:
        """
        Add new frame to stack.
        
        Args:
            frame: New frame
            
        Returns:
            Stacked frames (4, 84, 84)
        """
        processed = self.process_frame(frame)
        self.frames.append(processed)
        return np.array(self.frames)


class DQNAgent:
    """
    Deep Q-Network Agent.
    
    Implements the full DQN algorithm with:
    - Experience replay
    - Target network
    - Epsilon-greedy exploration
    """
    
    def __init__(
        self,
        n_actions: int,
        learning_rate: float = 0.00025,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_steps: int = 1000000,
        replay_buffer_size: int = 100000,
        batch_size: int = 32,
        target_update_frequency: int = 10000,
        learning_starts: int = 50000,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize DQN agent.
        
        Args:
            n_actions: Number of possible actions
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay_steps: Steps to decay epsilon
            replay_buffer_size: Size of replay buffer
            batch_size: Batch size for training
            target_update_frequency: Steps between target network updates
            learning_starts: Steps before training starts
            device: Device to use (cuda/cpu)
        """
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency
        self.learning_starts = learning_starts
        self.device = torch.device(device)
        
        # Epsilon schedule
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon = epsilon_start
        
        # Networks
        self.policy_net = DQNNetwork(n_actions).to(self.device)
        self.target_net = DQNNetwork(n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network is always in eval mode
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(replay_buffer_size)
        
        # Frame processor
        self.frame_processor = FrameProcessor()
        
        # Tracking
        self.steps = 0
        self.episodes = 0
        self.losses = []
        
    def get_epsilon(self) -> float:
        """Get current epsilon value (linear decay)."""
        progress = min(1.0, self.steps / self.epsilon_decay_steps)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state (4, 84, 84)
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training:
            self.epsilon = self.get_epsilon()
            if random.random() < self.epsilon:
                return random.randrange(self.n_actions)
        
        # Exploit: use network
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item()
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step.
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        # Don't train until we have enough samples
        if len(self.replay_buffer) < self.learning_starts:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Compute current Q values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q values
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss (Huber loss for stability)
        loss = F.smooth_l1_loss(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        
        self.losses.append(loss.item())
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from policy network to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
            'episodes': self.episodes,
        }, path)
        print(f"✓ Model saved to {path}")
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint.get('steps', 0)
        self.episodes = checkpoint.get('episodes', 0)
        print(f"✓ Model loaded from {path}")


def train_dqn(
    env_name: str = 'ALE/Pong-v5',
    n_episodes: int = 10000,
    max_steps: int = 100000,
    eval_frequency: int = 100,
    save_frequency: int = 1000,
    verbose: bool = True
) -> DQNAgent:
    """
    Train DQN agent on Atari game.
    
    Args:
        env_name: Gymnasium environment name
        n_episodes: Maximum number of episodes
        max_steps: Maximum total steps
        eval_frequency: Episodes between evaluations
        save_frequency: Episodes between model saves
        verbose: Print progress
        
    Returns:
        Trained DQN agent
    """
    if verbose:
        print("=" * 70)
        print(" " * 15 + f"TRAINING DQN ON {env_name}")
        print("=" * 70)
    
    # Create environment
    env = gym.make(env_name)
    n_actions = env.action_space.n
    
    if verbose:
        print(f"\n1. Environment Setup")
        print(f"   Game: {env_name}")
        print(f"   Actions: {n_actions}")
        print(f"   Frame size: 210x160x3 → 84x84x4 (preprocessed)")
    
    # Create agent
    agent = DQNAgent(
        n_actions=n_actions,
        learning_rate=0.00025,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay_steps=1000000,
        replay_buffer_size=100000,
        batch_size=32,
        target_update_frequency=10000,
        learning_starts=50000
    )
    
    if verbose:
        print(f"\n2. Agent Configuration")
        print(f"   Device: {agent.device}")
        print(f"   Network parameters: {sum(p.numel() for p in agent.policy_net.parameters()):,}")
        print(f"   Learning rate: {0.00025}")
        print(f"   Replay buffer size: {100000:,}")
        print(f"   Target update frequency: {10000:,} steps")
    
    # Metrics
    episode_rewards = []
    episode_lengths = []
    eval_rewards = []
    moving_avg_rewards = deque(maxlen=100)
    
    if verbose:
        print(f"\n3. Starting Training")
        print(f"   Total episodes: {n_episodes}")
        print(f"   Max steps: {max_steps:,}")
        print(f"   Learning starts at: {agent.learning_starts:,} steps")
        print("-" * 70)
    
    start_time = time.time()
    total_steps = 0
    
    for episode in range(n_episodes):
        # Reset environment
        obs, _ = env.reset()
        state = agent.frame_processor.reset(obs)
        
        episode_reward = 0
        episode_length = 0
        episode_start_steps = total_steps
        
        while total_steps < max_steps:
            # Select action
            action = agent.select_action(state, training=True)
            
            # Take action
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Process next state
            next_state = agent.frame_processor.step(next_obs)
            
            # Clip reward to [-1, 1] (DeepMind approach)
            clipped_reward = np.clip(reward, -1, 1)
            
            # Store transition
            agent.replay_buffer.push(state, action, clipped_reward, next_state, done)
            
            # Train
            loss = agent.train_step()
            
            # Update target network
            if total_steps % agent.target_update_frequency == 0:
                agent.update_target_network()
                if verbose and total_steps > 0:
                    print(f"   → Target network updated at step {total_steps:,}")
            
            # Update state
            state = next_state
            episode_reward += reward
            episode_length += 1
            total_steps += 1
            agent.steps = total_steps
            
            if done:
                break
        
        agent.episodes = episode + 1
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        moving_avg_rewards.append(episode_reward)
        
        # Logging
        if (episode + 1) % eval_frequency == 0:
            avg_reward = np.mean(moving_avg_rewards)
            avg_length = np.mean(list(moving_avg_rewards))
            elapsed_time = time.time() - start_time
            
            if verbose:
                print(f"\nEpisode {episode + 1}/{n_episodes}")
                print(f"  Steps: {total_steps:,} / {max_steps:,}")
                print(f"  Avg Reward (last 100): {avg_reward:.2f}")
                print(f"  Episode Length: {episode_length}")
                print(f"  Epsilon: {agent.epsilon:.3f}")
                print(f"  Replay Buffer: {len(agent.replay_buffer):,}")
                if agent.losses:
                    print(f"  Avg Loss: {np.mean(agent.losses[-100:]):.4f}")
                print(f"  Time: {elapsed_time:.1f}s ({total_steps/elapsed_time:.1f} steps/s)")
        
        # Save model
        if (episode + 1) % save_frequency == 0:
            agent.save(f'dqn_{env_name.replace("/", "_")}_episode_{episode+1}.pth')
        
        # Check if max steps reached
        if total_steps >= max_steps:
            if verbose:
                print(f"\n✓ Reached maximum steps: {max_steps:,}")
            break
    
    training_time = time.time() - start_time
    
    if verbose:
        print("\n" + "=" * 70)
        print(f"Training completed in {training_time/3600:.2f} hours!")
        print(f"Total steps: {total_steps:,}")
        print(f"Final avg reward (last 100): {np.mean(moving_avg_rewards):.2f}")
        print("=" * 70)
    
    env.close()
    return agent


def evaluate_agent(
    agent: DQNAgent,
    env_name: str,
    n_episodes: int = 10,
    render: bool = False,
    verbose: bool = True
) -> float:
    """
    Evaluate trained agent.
    
    Args:
        agent: Trained DQN agent
        env_name: Environment name
        n_episodes: Number of evaluation episodes
        render: Whether to render
        verbose: Print results
        
    Returns:
        Mean reward
    """
    env = gym.make(env_name, render_mode='human' if render else None)
    
    rewards = []
    lengths = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        state = agent.frame_processor.reset(obs)
        
        episode_reward = 0
        episode_length = 0
        
        while True:
            action = agent.select_action(state, training=False)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = agent.frame_processor.step(next_obs)
            episode_reward += reward
            episode_length += 1
            
            if done:
                break
        
        rewards.append(episode_reward)
        lengths.append(episode_length)
        
        if verbose:
            print(f"Episode {episode + 1}: Reward = {episode_reward:.1f}, Length = {episode_length}")
    
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    if verbose:
        print("\n" + "=" * 70)
        print("EVALUATION RESULTS")
        print("=" * 70)
        print(f"Episodes: {n_episodes}")
        print(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
        print(f"Mean Length: {np.mean(lengths):.1f}")
        print("=" * 70)
    
    env.close()
    return mean_reward


def main():
    """Main function."""
    print("\n" + "=" * 70)
    print(" " * 10 + "DEEP Q-NETWORK (DQN) FOR ATARI GAMES")
    print(" " * 15 + "Following DeepMind Nature 2015")
    print("=" * 70)
    
    # Train on Pong (easier Atari game, good for testing)
    agent = train_dqn(
        env_name='ALE/Pong-v5',
        n_episodes=10000,
        max_steps=1000000,  # 1M steps as in paper
        eval_frequency=100,
        save_frequency=500,
        verbose=True
    )
    
    # Evaluate
    print("\n" + "=" * 70)
    print("FINAL EVALUATION")
    print("=" * 70)
    evaluate_agent(agent, 'ALE/Pong-v5', n_episodes=10, verbose=True)
    
    # Save final model
    agent.save('dqn_atari_final.pth')
    
    print("\n" + "=" * 70)
    print(" " * 25 + "TRAINING COMPLETE!")
    print("=" * 70)
    print("\n🎓 Key Achievements:")
    print("  ✓ Implemented DeepMind's DQN architecture")
    print("  ✓ Used experience replay for sample efficiency")
    print("  ✓ Used target network for stable learning")
    print("  ✓ Processed raw pixels with CNNs")
    print("  ✓ Trained on Atari game from scratch")
    print("\n📚 Next Steps:")
    print("  - Try other Atari games (Breakout, Space Invaders)")
    print("  - Implement improvements (Double DQN, Dueling DQN, Rainbow)")
    print("  - Move to Policy Gradient methods (PPO, A3C)")
    print("=" * 70)


if __name__ == "__main__":
    main()

