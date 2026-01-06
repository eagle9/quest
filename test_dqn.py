"""Quick test of DQN components."""
import torch
import gymnasium as gym
import ale_py
import numpy as np
import sys

# Add ale_py to gymnasium
gym.register_envs(ale_py)

# Import our DQN classes
sys.path.append('/Users/xiaochuan.yi/aprojects/quest')
from dqn_atari import DQNNetwork, FrameProcessor, ReplayBuffer, DQNAgent

print("=" * 70)
print(" " * 25 + "DQN COMPONENT TEST")
print("=" * 70)

# Test 1: DQN Network
print("\n1. Testing DQN Network...")
network = DQNNetwork(n_actions=6)
dummy_input = torch.randn(1, 4, 84, 84) * 255  # Batch of 1, 4 channels, 84x84
output = network(dummy_input)
print(f"   ✓ Network forward pass successful")
print(f"   Input shape: {dummy_input.shape}")
print(f"   Output shape: {output.shape} (Q-values for 6 actions)")
print(f"   Network parameters: {sum(p.numel() for p in network.parameters()):,}")

# Test 2: Frame Processor
print("\n2. Testing Frame Processor...")
env = gym.make('ALE/Pong-v5')
obs, _ = env.reset()
processor = FrameProcessor()
state = processor.reset(obs)
print(f"   ✓ Frame processing successful")
print(f"   Raw frame: {obs.shape} (210x160x3 RGB)")
print(f"   Processed state: {state.shape} (4x84x84 stacked grayscale)")

# Test 3: Replay Buffer
print("\n3. Testing Replay Buffer...")
buffer = ReplayBuffer(capacity=1000)
for i in range(100):
    buffer.push(
        state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
        action=np.random.randint(0, 6),
        reward=np.random.randn(),
        next_state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
        done=False
    )
batch = buffer.sample(32)
print(f"   ✓ Replay buffer working")
print(f"   Buffer size: {len(buffer)}/1000")
print(f"   Batch size: {len(batch[0])}")

# Test 4: DQN Agent
print("\n4. Testing DQN Agent...")
agent = DQNAgent(n_actions=6, learning_starts=50)
print(f"   ✓ Agent created")
print(f"   Device: {agent.device}")
print(f"   Epsilon: {agent.epsilon}")

# Test action selection
action = agent.select_action(state, training=True)
print(f"   ✓ Action selection working")
print(f"   Selected action: {action}")

# Fill buffer and test training
print("\n5. Testing Training Step...")
for i in range(60):  # Fill buffer past learning_starts
    agent.replay_buffer.push(
        state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
        action=np.random.randint(0, 6),
        reward=np.random.randn(),
        next_state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
        done=False
    )

loss = agent.train_step()
print(f"   ✓ Training step successful")
print(f"   Loss: {loss:.4f}")

env.close()

print("\n" + "=" * 70)
print(" " * 20 + "ALL TESTS PASSED! ✅")
print("=" * 70)
print("\nYou're ready to train DQN on Atari games!")
print("\nTo start training:")
print("  python dqn_atari.py")
print()

