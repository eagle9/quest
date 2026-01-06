#!/usr/bin/env python3
"""
Monitor DQN training progress.
Shows real-time information about the training process.
"""
import subprocess
import time
import os

def check_process():
    """Check if DQN training process is running."""
    try:
        result = subprocess.run(
            ["ps", "aux"], 
            capture_output=True, 
            text=True
        )
        for line in result.stdout.split('\n'):
            if 'dqn_atari.py' in line and 'grep' not in line:
                parts = line.split()
                return {
                    'pid': parts[1],
                    'cpu': parts[2],
                    'mem': parts[3],
                    'time': parts[9],
                }
        return None
    except Exception as e:
        return None

def check_log_file():
    """Check log file information."""
    log_file = '/Users/xiaochuan.yi/aprojects/quest/dqn_training.log'
    if os.path.exists(log_file):
        size = os.path.getsize(log_file)
        with open(log_file, 'r') as f:
            lines = f.readlines()
        return {
            'size': size,
            'lines': len(lines),
            'last_line': lines[-1].strip() if lines else ''
        }
    return None

def check_checkpoints():
    """Check for saved model checkpoints."""
    quest_dir = '/Users/xiaochuan.yi/aprojects/quest'
    checkpoints = []
    for file in os.listdir(quest_dir):
        if file.endswith('.pth') and 'dqn' in file.lower():
            filepath = os.path.join(quest_dir, file)
            checkpoints.append({
                'name': file,
                'size': os.path.getsize(filepath),
                'mtime': os.path.getmtime(filepath)
            })
    return sorted(checkpoints, key=lambda x: x['mtime'], reverse=True)

print("=" * 70)
print(" " * 20 + "DQN TRAINING MONITOR")
print("=" * 70)
print()

# Check process
process = check_process()
if process:
    print("✅ TRAINING STATUS: RUNNING")
    print(f"   PID: {process['pid']}")
    print(f"   CPU Usage: {process['cpu']}%")
    print(f"   Memory: {process['mem']}%")
    print(f"   Running time: {process['time']}")
else:
    print("❌ TRAINING STATUS: NOT RUNNING")
    print("   The training process is not active.")

print()

# Check log file
log = check_log_file()
if log:
    print("📝 LOG FILE:")
    print(f"   Size: {log['size']} bytes")
    print(f"   Lines: {log['lines']}")
    if log['last_line']:
        print(f"   Last line: {log['last_line'][:60]}...")
else:
    print("📝 LOG FILE: Not found")

print()

# Check checkpoints
checkpoints = check_checkpoints()
if checkpoints:
    print(f"💾 MODEL CHECKPOINTS: {len(checkpoints)} found")
    for i, cp in enumerate(checkpoints[:3], 1):
        age = time.time() - cp['mtime']
        print(f"   {i}. {cp['name']} ({cp['size']/1024/1024:.1f} MB, {age/60:.0f} min ago)")
else:
    print("💾 MODEL CHECKPOINTS: None yet")
    print("   (Checkpoints save every 500 episodes)")

print()
print("=" * 70)
print()
print("📊 TRAINING INFORMATION:")
print()
print("Phase 1: Filling Replay Buffer (0-50k steps)")
print("  - Random actions only")
print("  - No learning yet")
print("  - Takes ~10-15 minutes")
print()
print("Phase 2: Initial Learning (50k-300k steps)")
print("  - Learning begins")
print("  - First checkpoint around episode 100")
print("  - Takes ~1-2 hours")
print()
print("Phase 3: Improvement (300k-1M steps)")
print("  - Agent gets better")
print("  - Multiple checkpoints saved")
print("  - Takes ~6-10 hours total")
print()
print("To check progress again:")
print("  python monitor_training.py")
print()
print("To view live log (last 50 lines):")
print("  tail -50 dqn_training.log")
print()
print("To check process:")
print("  ps aux | grep dqn_atari.py")
print()
print("=" * 70)

