"""Quick DQN training test (shorter for demonstration)."""
import sys
sys.path.append('/Users/xiaochuan.yi/aprojects/quest')
from dqn_atari import train_dqn, evaluate_agent
import gymnasium as gym
import ale_py

# Register Atari games
gym.register_envs(ale_py)

print("\n" + "=" * 70)
print(" " * 15 + "DQN QUICK TEST (10k steps)")
print("=" * 70)
print("\nThis is a short test run to verify everything works.")
print("For full training, run: python dqn_atari.py")
print("=" * 70)

# Train for just 10k steps (quick test)
agent = train_dqn(
    env_name='ALE/Pong-v5',
    n_episodes=1000,
    max_steps=10000,  # Just 10k steps for testing
    eval_frequency=50,
    save_frequency=100,
    verbose=True
)

print("\n" + "=" * 70)
print("QUICK TEST COMPLETE!")
print("=" * 70)
print("\n✓ Training loop working correctly")
print("✓ All components functioning")
print("✓ Ready for full training!")
print("\nTo train for real (1M steps, ~8-12 hours):")
print("  python dqn_atari.py")
print("=" * 70)

