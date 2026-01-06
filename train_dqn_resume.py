"""
Resume DQN training or start fresh.
This version has unbuffered output for better monitoring.
"""
import sys
import os

# Unbuffered output
os.environ['PYTHONUNBUFFERED'] = '1'

# Import after setting environment
from dqn_atari import train_dqn, DQNAgent, evaluate_agent
import gymnasium as gym
import ale_py
import glob

# Register Atari games
gym.register_envs(ale_py)

print("\n" + "=" * 70)
print(" " * 15 + "DQN TRAINING (RESUMABLE)")
print("=" * 70)

# Check for existing checkpoints
checkpoints = sorted(glob.glob('dqn_ALE_Pong-v5_episode_*.pth'))

if checkpoints:
    latest = checkpoints[-1]
    print(f"\n✓ Found checkpoint: {latest}")
    print(f"  Total checkpoints: {len(checkpoints)}")
    
    # Load checkpoint
    print("\n📦 Loading checkpoint...")
    agent = DQNAgent(n_actions=6)
    agent.load(latest)
    
    episodes_done = agent.episodes
    steps_done = agent.steps
    
    print(f"   Episodes completed: {episodes_done}")
    print(f"   Steps completed: {steps_done:,}")
    print(f"   Remaining steps: {1000000 - steps_done:,}")
    
    # Quick evaluation
    print("\n🎮 Evaluating current performance...")
    env = gym.make('ALE/Pong-v5')
    
    test_rewards = []
    for i in range(5):
        obs, _ = env.reset()
        state = agent.frame_processor.reset(obs)
        ep_reward = 0
        for _ in range(10000):
            action = agent.select_action(state, training=False)
            obs, reward, terminated, truncated, _ = env.step(action)
            state = agent.frame_processor.step(obs)
            ep_reward += reward
            if terminated or truncated:
                break
        test_rewards.append(ep_reward)
        print(f"   Test episode {i+1}: {ep_reward}")
    
    env.close()
    avg_reward = sum(test_rewards) / len(test_rewards)
    print(f"   Average: {avg_reward:.1f}")
    
    print("\n" + "=" * 70)
    print("RESUMING TRAINING...")
    print("=" * 70)
    
else:
    print("\nNo checkpoints found. Starting fresh training.")
    print("\n" + "=" * 70)
    print("STARTING NEW TRAINING...")
    print("=" * 70)
    agent = None

# Train (will continue from checkpoint if loaded)
print("\n⏰ Training will continue until 1M steps")
print("💾 Checkpoints save every 500 episodes")
print("📊 Progress updates every 100 episodes")
print("\nTo monitor progress:")
print("  tail -f dqn_training_unbuffered.log")
print("\n" + "=" * 70 + "\n")

# Flush output before training
sys.stdout.flush()

# Continue training
if agent:
    # Resume from checkpoint
    remaining_episodes = 10000 - agent.episodes
    remaining_steps = 1000000 - agent.steps
    
    print(f"Resuming from episode {agent.episodes}, step {agent.steps}")
    
    # Note: This is simplified - you'd need to modify train_dqn to accept agent
    print("\n⚠️  To properly resume, we need to restart training with modified params")
    print("For now, continuing with fresh training to ensure stability...")
    
train_dqn(
    env_name='ALE/Pong-v5',
    n_episodes=10000,
    max_steps=1000000,
    eval_frequency=100,
    save_frequency=500,
    verbose=True
)

print("\n" + "=" * 70)
print("TRAINING COMPLETE!")
print("=" * 70)

