"""
Q-Learning for Taxi-v3 Environment
===================================
This program implements Q-Learning, a model-free RL algorithm, for the classic Taxi problem.

Key Differences from MDP Solver:
- Model-Free: Don't need to know transition probabilities P(s'|s,a)
- Learn from Experience: Agent interacts with environment and learns
- Temporal Difference Learning: Update Q-values after each step

Q-Learning Update Rule:
Q(s,a) ← Q(s,a) + α[R + γ·max_a' Q(s',a') - Q(s,a)]
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import gymnasium as gym
from typing import Tuple, List, Dict
import time
from collections import deque


class QLearningAgent:
    """
    Q-Learning Agent for discrete state and action spaces.
    
    Q-Learning is OFF-POLICY: learns optimal policy while following exploratory policy.
    """
    
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995
    ):
        """
        Initialize Q-Learning Agent.
        
        Args:
            n_states: Number of states in environment
            n_actions: Number of actions in environment
            learning_rate (α): How much to update Q-values (0-1)
            discount_factor (γ): How much to value future rewards (0-1)
            epsilon (ε): Exploration rate - probability of random action
            epsilon_min: Minimum exploration rate
            epsilon_decay: Rate at which epsilon decreases
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        # Initialize Q-table: Q(s,a) for all state-action pairs
        # Start optimistically (all zeros encourages exploration)
        self.q_table = np.zeros((n_states, n_actions))
        
        # Track statistics
        self.training_error = []
        
    def get_action(self, state: int, train: bool = True) -> int:
        """
        Epsilon-greedy action selection.
        
        With probability ε: explore (random action)
        With probability 1-ε: exploit (best known action)
        
        Args:
            state: Current state
            train: If True, use epsilon-greedy; if False, always exploit
            
        Returns:
            action: Selected action
        """
        if train and np.random.random() < self.epsilon:
            # EXPLORE: Random action
            return np.random.randint(self.n_actions)
        else:
            # EXPLOIT: Best action according to Q-table
            return np.argmax(self.q_table[state])
    
    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """
        Q-Learning Update (Temporal Difference Learning).
        
        This is the CORE of Q-Learning!
        
        Q(s,a) ← Q(s,a) + α[R + γ·max_a' Q(s',a') - Q(s,a)]
                          ↑_____________________________↑
                                    TD Error
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        # Current Q-value estimate
        current_q = self.q_table[state, action]
        
        if done:
            # Terminal state: no future rewards
            target_q = reward
        else:
            # Bellman optimality: best possible future value
            max_next_q = np.max(self.q_table[next_state])
            target_q = reward + self.gamma * max_next_q
        
        # Temporal Difference (TD) Error
        td_error = target_q - current_q
        
        # Update Q-value: move towards target
        self.q_table[state, action] += self.lr * td_error
        
        # Track error for analysis
        self.training_error.append(abs(td_error))
    
    def decay_epsilon(self):
        """
        Decay exploration rate over time.
        
        Early training: High ε (explore a lot)
        Late training: Low ε (exploit learned policy)
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_policy(self) -> np.ndarray:
        """Extract greedy policy from Q-table."""
        return np.argmax(self.q_table, axis=1)
    
    def get_state_value(self) -> np.ndarray:
        """Get value function V(s) = max_a Q(s,a)."""
        return np.max(self.q_table, axis=1)


def train_q_learning(
    env: gym.Env,
    agent: QLearningAgent,
    n_episodes: int = 10000,
    max_steps: int = 200,
    eval_frequency: int = 500,
    verbose: bool = True
) -> Dict:
    """
    Train Q-Learning agent.
    
    Args:
        env: Gymnasium environment
        agent: Q-Learning agent
        n_episodes: Number of training episodes
        max_steps: Maximum steps per episode
        eval_frequency: How often to evaluate agent
        verbose: Print progress
        
    Returns:
        metrics: Dictionary with training metrics
    """
    if verbose:
        print("=" * 70)
        print(" " * 20 + "TRAINING Q-LEARNING AGENT")
        print("=" * 70)
    
    # Metrics tracking
    episode_rewards = []
    episode_lengths = []
    eval_rewards = []
    eval_episodes = []
    epsilons = []
    
    # Moving average window
    reward_window = deque(maxlen=100)
    
    start_time = time.time()
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(max_steps):
            # Select action using epsilon-greedy
            action = agent.get_action(state, train=True)
            
            # Take action in environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Q-Learning update
            agent.update(state, action, reward, next_state, done)
            
            # Update state and metrics
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            if done:
                break
        
        # Decay exploration rate
        agent.decay_epsilon()
        
        # Record metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        reward_window.append(episode_reward)
        epsilons.append(agent.epsilon)
        
        # Periodic evaluation
        if (episode + 1) % eval_frequency == 0:
            eval_reward = evaluate_agent(env, agent, n_episodes=100, max_steps=max_steps, verbose=False)
            eval_rewards.append(eval_reward)
            eval_episodes.append(episode + 1)
            
            avg_reward = np.mean(reward_window)
            avg_length = np.mean(list(reward_window)[-100:] if len(episode_lengths) > 100 else episode_lengths)
            
            if verbose:
                print(f"\nEpisode {episode + 1}/{n_episodes}")
                print(f"  Avg Reward (last 100): {avg_reward:.2f}")
                print(f"  Avg Length (last 100): {avg_length:.1f}")
                print(f"  Eval Reward: {eval_reward:.2f}")
                print(f"  Epsilon: {agent.epsilon:.3f}")
                print(f"  Time: {time.time() - start_time:.1f}s")
    
    training_time = time.time() - start_time
    
    if verbose:
        print("\n" + "=" * 70)
        print(f"Training completed in {training_time:.1f} seconds!")
        print(f"Final average reward (last 100): {np.mean(reward_window):.2f}")
        print("=" * 70)
    
    return {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'eval_rewards': eval_rewards,
        'eval_episodes': eval_episodes,
        'epsilons': epsilons,
        'training_time': training_time
    }


def evaluate_agent(
    env: gym.Env,
    agent: QLearningAgent,
    n_episodes: int = 100,
    max_steps: int = 200,
    verbose: bool = True
) -> float:
    """
    Evaluate trained agent (no exploration).
    
    Args:
        env: Gymnasium environment
        agent: Trained Q-Learning agent
        n_episodes: Number of evaluation episodes
        max_steps: Maximum steps per episode
        verbose: Print results
        
    Returns:
        mean_reward: Average reward over evaluation episodes
    """
    total_rewards = []
    total_lengths = []
    success_count = 0
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(max_steps):
            # Always exploit (no exploration)
            action = agent.get_action(state, train=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            if done:
                if reward > 0:  # Successful delivery
                    success_count += 1
                break
        
        total_rewards.append(episode_reward)
        total_lengths.append(episode_length)
    
    mean_reward = np.mean(total_rewards)
    std_reward = np.std(total_rewards)
    mean_length = np.mean(total_lengths)
    success_rate = success_count / n_episodes * 100
    
    if verbose:
        print("\n" + "=" * 70)
        print(" " * 25 + "EVALUATION RESULTS")
        print("=" * 70)
        print(f"Episodes: {n_episodes}")
        print(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
        print(f"Mean Episode Length: {mean_length:.1f} steps")
        print(f"Success Rate: {success_rate:.1f}%")
        print("=" * 70)
    
    return mean_reward


def visualize_training(metrics: Dict, save_path: str = 'q_learning_training.png'):
    """
    Visualize training progress.
    
    Args:
        metrics: Dictionary with training metrics
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Episode Rewards with Moving Average
    ax = axes[0, 0]
    episode_rewards = metrics['episode_rewards']
    episodes = range(1, len(episode_rewards) + 1)
    
    # Raw rewards (transparent)
    ax.plot(episodes, episode_rewards, alpha=0.3, label='Episode Reward')
    
    # Moving average (smooth)
    window = 100
    moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
    ax.plot(range(window, len(episode_rewards) + 1), moving_avg, 
            linewidth=2, label=f'{window}-Episode Moving Avg', color='red')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title('Learning Curve: Reward per Episode')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Episode Lengths
    ax = axes[0, 1]
    episode_lengths = metrics['episode_lengths']
    
    ax.plot(episodes, episode_lengths, alpha=0.3, label='Episode Length')
    moving_avg_length = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
    ax.plot(range(window, len(episode_lengths) + 1), moving_avg_length,
            linewidth=2, label=f'{window}-Episode Moving Avg', color='orange')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Steps')
    ax.set_title('Episode Length (Lower is Better)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Evaluation Performance
    ax = axes[1, 0]
    if metrics['eval_rewards']:
        ax.plot(metrics['eval_episodes'], metrics['eval_rewards'], 
                marker='o', linewidth=2, markersize=6, color='green')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Average Reward')
        ax.set_title('Evaluation Performance (100 episodes, greedy)')
        ax.grid(True, alpha=0.3)
    
    # Plot 4: Epsilon Decay
    ax = axes[1, 1]
    ax.plot(episodes, metrics['epsilons'], linewidth=2, color='purple')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Epsilon (ε)')
    ax.set_title('Exploration Rate Decay')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved training visualization: {save_path}")
    
    return fig


def visualize_q_table(agent: QLearningAgent, env_name: str = 'Taxi-v3', 
                      save_path: str = 'q_table_heatmap.png'):
    """
    Visualize Q-table as heatmap.
    
    Args:
        agent: Trained Q-Learning agent
        env_name: Environment name
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Q-table heatmap (sample of states)
    ax = axes[0]
    
    # For Taxi, show sample of states (too many to show all 500)
    n_states_to_show = min(100, agent.n_states)
    state_indices = np.linspace(0, agent.n_states - 1, n_states_to_show, dtype=int)
    q_sample = agent.q_table[state_indices]
    
    im = ax.imshow(q_sample.T, aspect='auto', cmap='viridis')
    ax.set_xlabel('State (sample)')
    ax.set_ylabel('Action')
    ax.set_title(f'Q-Table Heatmap ({env_name})')
    
    # Action labels for Taxi
    if env_name == 'Taxi-v3':
        ax.set_yticks(range(6))
        ax.set_yticklabels(['South', 'North', 'East', 'West', 'Pickup', 'Dropoff'])
    
    plt.colorbar(im, ax=ax, label='Q-value')
    
    # Plot 2: State Value Distribution
    ax = axes[1]
    state_values = agent.get_state_value()
    ax.hist(state_values, bins=50, edgecolor='black', alpha=0.7)
    ax.set_xlabel('State Value V(s) = max_a Q(s,a)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of State Values')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved Q-table visualization: {save_path}")
    
    return fig


def demonstrate_learned_policy(env: gym.Env, agent: QLearningAgent, n_episodes: int = 3):
    """
    Demonstrate learned policy with detailed output.
    
    Args:
        env: Gymnasium environment
        agent: Trained Q-Learning agent
        n_episodes: Number of episodes to demonstrate
    """
    print("\n" + "=" * 70)
    print(" " * 20 + "DEMONSTRATING LEARNED POLICY")
    print("=" * 70)
    
    action_names = ['South', 'North', 'East', 'West', 'Pickup', 'Dropoff']
    
    for episode in range(n_episodes):
        print(f"\n--- Episode {episode + 1} ---")
        state, _ = env.reset()
        episode_reward = 0
        
        print(f"Initial state: {state}")
        
        for step in range(50):  # Max 50 steps
            action = agent.get_action(state, train=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            
            print(f"Step {step + 1}: State {state} -> Action {action_names[action]} -> "
                  f"State {next_state} (Reward: {reward:+.0f})")
            
            state = next_state
            
            if done:
                print(f"Episode finished! Total reward: {episode_reward}")
                if reward > 0:
                    print("✓ Successfully delivered passenger!")
                break
        
        if not done:
            print("Episode did not complete within step limit.")


def compare_to_random_policy(env: gym.Env, agent: QLearningAgent, n_episodes: int = 100):
    """
    Compare learned policy to random policy.
    
    Args:
        env: Gymnasium environment
        agent: Trained Q-Learning agent
        n_episodes: Number of episodes for comparison
    """
    print("\n" + "=" * 70)
    print(" " * 15 + "COMPARING TO RANDOM POLICY")
    print("=" * 70)
    
    # Evaluate learned policy
    learned_rewards = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        for _ in range(200):
            action = agent.get_action(state, train=False)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            if terminated or truncated:
                break
        learned_rewards.append(episode_reward)
    
    # Evaluate random policy
    random_rewards = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        for _ in range(200):
            action = env.action_space.sample()  # Random action
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            if terminated or truncated:
                break
        random_rewards.append(episode_reward)
    
    print(f"\nLearned Policy:")
    print(f"  Mean Reward: {np.mean(learned_rewards):.2f} ± {np.std(learned_rewards):.2f}")
    print(f"  Success Rate: {sum(1 for r in learned_rewards if r > 0) / n_episodes * 100:.1f}%")
    
    print(f"\nRandom Policy:")
    print(f"  Mean Reward: {np.mean(random_rewards):.2f} ± {np.std(random_rewards):.2f}")
    print(f"  Success Rate: {sum(1 for r in random_rewards if r > 0) / n_episodes * 100:.1f}%")
    
    improvement = (np.mean(learned_rewards) - np.mean(random_rewards)) / abs(np.mean(random_rewards)) * 100
    print(f"\n📈 Improvement over random: {improvement:.1f}%")
    print("=" * 70)


def main():
    """Main function to run Q-Learning on Taxi-v3."""
    print("\n" + "=" * 70)
    print(" " * 15 + "Q-LEARNING FOR TAXI-V3 ENVIRONMENT")
    print("=" * 70)
    
    # 1. Create environment
    print("\n1. Creating Taxi-v3 Environment...")
    env = gym.make('Taxi-v3')
    
    print(f"   State space size: {env.observation_space.n}")
    print(f"   Action space size: {env.action_space.n}")
    print(f"   Actions: South, North, East, West, Pickup, Dropoff")
    
    print("\n   Environment Description:")
    print("   - 5x5 grid world with taxi")
    print("   - 4 pickup/dropoff locations: R(ed), G(reen), Y(ellow), B(lue)")
    print("   - Goal: Pick up passenger and drop at correct location")
    print("   - Rewards: +20 for successful dropoff, -10 for illegal pickup/dropoff")
    print("   -          -1 for each step (encourages efficiency)")
    
    # 2. Create agent
    print("\n2. Creating Q-Learning Agent...")
    agent = QLearningAgent(
        n_states=env.observation_space.n,
        n_actions=env.action_space.n,
        learning_rate=0.1,        # α: How fast to learn
        discount_factor=0.99,     # γ: Value future rewards
        epsilon=1.0,              # ε: Start with full exploration
        epsilon_min=0.01,         # Minimum exploration
        epsilon_decay=0.995       # Decay rate
    )
    
    print(f"   Learning rate (α): {agent.lr}")
    print(f"   Discount factor (γ): {agent.gamma}")
    print(f"   Initial epsilon (ε): {agent.epsilon}")
    print(f"   Q-table shape: {agent.q_table.shape}")
    
    # 3. Train agent
    print("\n3. Training Agent...")
    metrics = train_q_learning(
        env=env,
        agent=agent,
        n_episodes=10000,
        max_steps=200,
        eval_frequency=1000,
        verbose=True
    )
    
    # 4. Evaluate final performance
    print("\n4. Final Evaluation...")
    evaluate_agent(env, agent, n_episodes=100, verbose=True)
    
    # 5. Visualize results
    print("\n5. Creating Visualizations...")
    visualize_training(metrics)
    visualize_q_table(agent)
    
    # 6. Demonstrate learned policy
    demonstrate_learned_policy(env, agent, n_episodes=3)
    
    # 7. Compare to random policy
    compare_to_random_policy(env, agent, n_episodes=100)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "Q-LEARNING COMPLETE!")
    print("=" * 70)
    print("\n🎓 Key Takeaways:")
    print("1. Q-Learning learns WITHOUT knowing transition probabilities")
    print("2. Exploration vs Exploitation trade-off (epsilon-greedy)")
    print("3. Temporal Difference learning updates Q-values incrementally")
    print("4. The agent learned an optimal policy through trial and error!")
    print("\n📚 Next Steps:")
    print("- Try different hyperparameters (α, γ, ε decay)")
    print("- Implement SARSA (on-policy alternative to Q-Learning)")
    print("- Move to Deep Q-Networks (DQN) for complex environments")
    print("=" * 70)
    
    # plt.show()  # Don't show plots in non-interactive mode
    env.close()


if __name__ == "__main__":
    main()

