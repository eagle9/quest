"""
Evaluate the saved DQN checkpoint.
"""
import sys
sys.path.append('/Users/xiaochuan.yi/aprojects/quest')

from dqn_atari import DQNAgent
import gymnasium as gym
import ale_py
import numpy as np

# Register Atari
gym.register_envs(ale_py)

print("=" * 70)
print(" " * 20 + "EVALUATING DQN CHECKPOINT")
print("=" * 70)

# Load checkpoint
checkpoint_path = '/Users/xiaochuan.yi/aprojects/quest/dqn_ALE_Pong-v5_episode_500.pth'
print(f"\n📦 Loading: dqn_ALE_Pong-v5_episode_500.pth")

agent = DQNAgent(n_actions=6)
agent.load(checkpoint_path)

print(f"   Episodes trained: {agent.episodes}")
print(f"   Steps trained: {agent.steps:,}")
print(f"   Current epsilon: {agent.epsilon:.3f}")

# Evaluate
print("\n🎮 Running 10 test episodes...")
print("-" * 70)

env = gym.make('ALE/Pong-v5')
rewards = []

for episode in range(10):
    obs, _ = env.reset()
    state = agent.frame_processor.reset(obs)
    
    episode_reward = 0
    steps = 0
    
    for step in range(10000):
        action = agent.select_action(state, training=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        state = agent.frame_processor.step(obs)
        
        episode_reward += reward
        steps += 1
        
        if terminated or truncated:
            break
    
    rewards.append(episode_reward)
    print(f"Episode {episode+1:2d}: Reward = {episode_reward:6.1f}, Steps = {steps:4d}")

env.close()

# Summary
print("-" * 70)
print("\n📊 EVALUATION SUMMARY:")
print(f"   Mean Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
print(f"   Min Reward:  {min(rewards):.1f}")
print(f"   Max Reward:  {max(rewards):.1f}")
print(f"   Median:      {np.median(rewards):.1f}")

# Interpretation
mean_reward = np.mean(rewards)
print("\n🎯 PERFORMANCE LEVEL:")
if mean_reward < -18:
    print("   📉 Random policy level (-21 baseline)")
    print("   Agent hasn't learned much yet")
elif mean_reward < -10:
    print("   📊 Early learning phase")
    print("   Agent starting to understand the game")
elif mean_reward < 0:
    print("   📈 Improving - agent learning strategies")
elif mean_reward < 10:
    print("   ✅ Competent - agent playing reasonably well")
else:
    print("   🌟 Strong performance - agent mastered the game!")

print("\n" + "=" * 70)

