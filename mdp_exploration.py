"""
MDP (Markov Decision Process) Exploration
==========================================
This program demonstrates MDP concepts and algorithms for Reinforcement Learning.

Topics covered:
1. GridWorld MDP Environment
2. Bellman Equations
3. Value Iteration
4. Policy Iteration
5. Policy Evaluation
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import time


class GridWorld:
    """
    A simple GridWorld MDP environment.
    
    The agent navigates a grid to reach a goal while avoiding obstacles.
    States: Grid cells (row, col)
    Actions: Up, Down, Left, Right
    Rewards: +1 for goal, -1 for obstacles, -0.04 for each step
    """
    
    def __init__(self, size: Tuple[int, int] = (4, 4)):
        self.rows, self.cols = size
        self.n_states = self.rows * self.cols
        self.n_actions = 4  # Up, Down, Left, Right
        
        # Action definitions
        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        self.action_effects = {
            'UP': (-1, 0),
            'DOWN': (1, 0),
            'LEFT': (0, -1),
            'RIGHT': (0, 1)
        }
        
        # Define special states
        self.goal_states = [(0, 3)]  # Top-right corner
        self.obstacle_states = [(1, 1)]  # Obstacle in the middle
        self.terminal_states = self.goal_states
        
        # Rewards
        self.step_reward = -0.04
        self.goal_reward = 1.0
        self.obstacle_reward = -1.0
        
        # Transition probability (stochastic environment)
        self.prob_intended = 0.8  # Probability of going in intended direction
        self.prob_perpendicular = 0.1  # Probability of going perpendicular
        
    def state_to_index(self, state: Tuple[int, int]) -> int:
        """Convert (row, col) to flat state index."""
        return state[0] * self.cols + state[1]
    
    def index_to_state(self, index: int) -> Tuple[int, int]:
        """Convert flat state index to (row, col)."""
        return (index // self.cols, index % self.cols)
    
    def is_terminal(self, state: Tuple[int, int]) -> bool:
        """Check if state is terminal."""
        return state in self.terminal_states
    
    def get_reward(self, state: Tuple[int, int]) -> float:
        """Get reward for reaching a state."""
        if state in self.goal_states:
            return self.goal_reward
        elif state in self.obstacle_states:
            return self.obstacle_reward
        else:
            return self.step_reward
    
    def get_next_state(self, state: Tuple[int, int], action: str) -> Tuple[int, int]:
        """Get next state given current state and action (deterministic)."""
        if self.is_terminal(state):
            return state
        
        dr, dc = self.action_effects[action]
        next_row = max(0, min(self.rows - 1, state[0] + dr))
        next_col = max(0, min(self.cols - 1, state[1] + dc))
        
        return (next_row, next_col)
    
    def get_transitions(self, state: Tuple[int, int], action: str) -> List[Tuple[float, Tuple[int, int], float]]:
        """
        Get all possible transitions from state taking action.
        Returns: List of (probability, next_state, reward) tuples
        """
        if self.is_terminal(state):
            return [(1.0, state, 0.0)]
        
        transitions = []
        action_idx = self.actions.index(action)
        
        # Intended direction
        intended_next = self.get_next_state(state, action)
        intended_reward = self.get_reward(intended_next)
        
        # Perpendicular directions
        perpendicular_actions = []
        if action in ['UP', 'DOWN']:
            perpendicular_actions = ['LEFT', 'RIGHT']
        else:
            perpendicular_actions = ['UP', 'DOWN']
        
        # Build transition list
        transitions.append((self.prob_intended, intended_next, intended_reward))
        
        for perp_action in perpendicular_actions:
            perp_next = self.get_next_state(state, perp_action)
            perp_reward = self.get_reward(perp_next)
            transitions.append((self.prob_perpendicular, perp_next, perp_reward))
        
        return transitions
    
    def visualize_grid(self, values: np.ndarray = None, policy: np.ndarray = None, title: str = "GridWorld"):
        """Visualize the grid with optional values and policy."""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Draw grid
        for i in range(self.rows + 1):
            ax.plot([0, self.cols], [i, i], 'k-', linewidth=1)
        for j in range(self.cols + 1):
            ax.plot([j, j], [0, self.rows], 'k-', linewidth=1)
        
        # Color cells
        for i in range(self.rows):
            for j in range(self.cols):
                state = (i, j)
                
                # Color special states
                if state in self.goal_states:
                    ax.add_patch(plt.Rectangle((j, self.rows - i - 1), 1, 1, 
                                              facecolor='green', alpha=0.3))
                    ax.text(j + 0.5, self.rows - i - 0.5, 'GOAL', 
                           ha='center', va='center', fontsize=10, fontweight='bold')
                elif state in self.obstacle_states:
                    ax.add_patch(plt.Rectangle((j, self.rows - i - 1), 1, 1, 
                                              facecolor='red', alpha=0.3))
                    ax.text(j + 0.5, self.rows - i - 0.5, 'X', 
                           ha='center', va='center', fontsize=14, fontweight='bold')
                
                # Display values
                if values is not None:
                    state_idx = self.state_to_index(state)
                    value_text = f'{values[state_idx]:.2f}'
                    y_offset = 0.3 if policy is not None else 0.0
                    ax.text(j + 0.5, self.rows - i - 0.5 + y_offset, value_text,
                           ha='center', va='center', fontsize=9)
                
                # Display policy
                if policy is not None:
                    state_idx = self.state_to_index(state)
                    action_idx = policy[state_idx]
                    arrow_map = {0: '↑', 1: '↓', 2: '←', 3: '→'}
                    ax.text(j + 0.5, self.rows - i - 0.7, arrow_map[action_idx],
                           ha='center', va='center', fontsize=16)
        
        ax.set_xlim(0, self.cols)
        ax.set_ylim(0, self.rows)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig


class MDPSolver:
    """Solvers for MDP problems."""
    
    @staticmethod
    def value_iteration(env: GridWorld, gamma: float = 0.99, theta: float = 1e-6, max_iterations: int = 1000):
        """
        Value Iteration Algorithm
        
        Iteratively update value function until convergence.
        V(s) = max_a Σ P(s'|s,a)[R(s,a,s') + γV(s')]
        
        Args:
            env: GridWorld environment
            gamma: Discount factor
            theta: Convergence threshold
            max_iterations: Maximum number of iterations
            
        Returns:
            values: Optimal state values
            policy: Optimal policy
            history: Value history for visualization
        """
        print("=" * 50)
        print("VALUE ITERATION")
        print("=" * 50)
        
        # Initialize
        V = np.zeros(env.n_states)
        history = [V.copy()]
        
        for iteration in range(max_iterations):
            delta = 0
            V_new = V.copy()
            
            # Update value for each state
            for state_idx in range(env.n_states):
                state = env.index_to_state(state_idx)
                
                if env.is_terminal(state):
                    continue
                
                # Compute value for each action
                action_values = []
                for action in env.actions:
                    transitions = env.get_transitions(state, action)
                    value = 0
                    for prob, next_state, reward in transitions:
                        next_idx = env.state_to_index(next_state)
                        value += prob * (reward + gamma * V[next_idx])
                    action_values.append(value)
                
                # Take maximum over actions (Bellman optimality equation)
                V_new[state_idx] = max(action_values)
                delta = max(delta, abs(V_new[state_idx] - V[state_idx]))
            
            V = V_new
            history.append(V.copy())
            
            if iteration % 10 == 0:
                print(f"Iteration {iteration}: Max delta = {delta:.6f}")
            
            # Check convergence
            if delta < theta:
                print(f"\nConverged after {iteration + 1} iterations!")
                break
        
        # Extract optimal policy
        policy = np.zeros(env.n_states, dtype=int)
        for state_idx in range(env.n_states):
            state = env.index_to_state(state_idx)
            
            if env.is_terminal(state):
                continue
            
            action_values = []
            for action in env.actions:
                transitions = env.get_transitions(state, action)
                value = 0
                for prob, next_state, reward in transitions:
                    next_idx = env.state_to_index(next_state)
                    value += prob * (reward + gamma * V[next_idx])
                action_values.append(value)
            
            policy[state_idx] = np.argmax(action_values)
        
        return V, policy, history
    
    @staticmethod
    def policy_evaluation(env: GridWorld, policy: np.ndarray, gamma: float = 0.99, 
                         theta: float = 1e-6, max_iterations: int = 1000):
        """
        Policy Evaluation
        
        Evaluate a given policy by computing its value function.
        V^π(s) = Σ_a π(a|s) Σ_s' P(s'|s,a)[R(s,a,s') + γV^π(s')]
        
        Args:
            env: GridWorld environment
            policy: Policy to evaluate (state -> action mapping)
            gamma: Discount factor
            theta: Convergence threshold
            max_iterations: Maximum iterations
            
        Returns:
            values: Value function for the policy
        """
        V = np.zeros(env.n_states)
        
        for iteration in range(max_iterations):
            delta = 0
            V_new = V.copy()
            
            for state_idx in range(env.n_states):
                state = env.index_to_state(state_idx)
                
                if env.is_terminal(state):
                    continue
                
                # Get action from policy
                action_idx = policy[state_idx]
                action = env.actions[action_idx]
                
                # Compute expected value
                value = 0
                transitions = env.get_transitions(state, action)
                for prob, next_state, reward in transitions:
                    next_idx = env.state_to_index(next_state)
                    value += prob * (reward + gamma * V[next_idx])
                
                V_new[state_idx] = value
                delta = max(delta, abs(V_new[state_idx] - V[state_idx]))
            
            V = V_new
            
            if delta < theta:
                break
        
        return V
    
    @staticmethod
    def policy_iteration(env: GridWorld, gamma: float = 0.99, max_iterations: int = 100):
        """
        Policy Iteration Algorithm
        
        Alternates between:
        1. Policy Evaluation: Compute V^π
        2. Policy Improvement: π'(s) = argmax_a Q^π(s,a)
        
        Args:
            env: GridWorld environment
            gamma: Discount factor
            max_iterations: Maximum iterations
            
        Returns:
            values: Optimal state values
            policy: Optimal policy
            history: Policy improvement history
        """
        print("=" * 50)
        print("POLICY ITERATION")
        print("=" * 50)
        
        # Initialize with random policy
        policy = np.random.randint(0, env.n_actions, size=env.n_states)
        history = []
        
        for iteration in range(max_iterations):
            print(f"\nIteration {iteration + 1}")
            
            # Policy Evaluation
            V = MDPSolver.policy_evaluation(env, policy, gamma)
            history.append((policy.copy(), V.copy()))
            
            # Policy Improvement
            policy_stable = True
            new_policy = policy.copy()
            
            for state_idx in range(env.n_states):
                state = env.index_to_state(state_idx)
                
                if env.is_terminal(state):
                    continue
                
                old_action = policy[state_idx]
                
                # Find best action
                action_values = []
                for action in env.actions:
                    transitions = env.get_transitions(state, action)
                    value = 0
                    for prob, next_state, reward in transitions:
                        next_idx = env.state_to_index(next_state)
                        value += prob * (reward + gamma * V[next_idx])
                    action_values.append(value)
                
                new_policy[state_idx] = np.argmax(action_values)
                
                if old_action != new_policy[state_idx]:
                    policy_stable = False
            
            policy = new_policy
            
            if policy_stable:
                print(f"\nPolicy converged after {iteration + 1} iterations!")
                break
        
        # Final evaluation
        V = MDPSolver.policy_evaluation(env, policy, gamma)
        
        return V, policy, history


def demonstrate_bellman_equations():
    """Demonstrate Bellman Equations with simple examples."""
    print("\n" + "=" * 70)
    print("BELLMAN EQUATIONS DEMONSTRATION")
    print("=" * 70)
    
    print("\n1. Bellman Expectation Equation (for a given policy π):")
    print("   V^π(s) = Σ_a π(a|s) Σ_s' P(s'|s,a)[R(s,a,s') + γV^π(s')]")
    print("   → Tells us the value of a state under policy π")
    
    print("\n2. Bellman Optimality Equation (for optimal policy):")
    print("   V*(s) = max_a Σ_s' P(s'|s,a)[R(s,a,s') + γV*(s')]")
    print("   → Tells us the value of a state under the optimal policy")
    
    print("\n3. Key Insight:")
    print("   The optimal value satisfies the Bellman optimality equation.")
    print("   We can find V* by iteratively applying this equation (Value Iteration).")
    print("   Or we can iteratively improve a policy (Policy Iteration).")


def compare_algorithms(env: GridWorld, gamma: float = 0.99):
    """Compare Value Iteration and Policy Iteration."""
    print("\n" + "=" * 70)
    print("COMPARING VALUE ITERATION vs POLICY ITERATION")
    print("=" * 70)
    
    # Value Iteration
    start_time = time.time()
    V_vi, policy_vi, history_vi = MDPSolver.value_iteration(env, gamma)
    time_vi = time.time() - start_time
    
    print(f"\nValue Iteration took {time_vi:.4f} seconds")
    print(f"Number of iterations: {len(history_vi)}")
    
    # Policy Iteration
    start_time = time.time()
    V_pi, policy_pi, history_pi = MDPSolver.policy_iteration(env, gamma)
    time_pi = time.time() - start_time
    
    print(f"\nPolicy Iteration took {time_pi:.4f} seconds")
    print(f"Number of iterations: {len(history_pi)}")
    
    # Compare results
    print("\n" + "=" * 50)
    print("COMPARISON")
    print("=" * 50)
    print(f"Value difference (L2): {np.linalg.norm(V_vi - V_pi):.6f}")
    print(f"Policy difference: {np.sum(policy_vi != policy_pi)} states differ")
    
    return V_vi, policy_vi, V_pi, policy_pi


def visualize_convergence(history: List[np.ndarray], env: GridWorld):
    """Visualize how values converge over iterations."""
    history_array = np.array(history)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Value convergence for each state
    ax = axes[0]
    for state_idx in range(min(5, env.n_states)):  # Plot first 5 states
        state = env.index_to_state(state_idx)
        ax.plot(history_array[:, state_idx], label=f'State {state}')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Value')
    ax.set_title('Value Convergence by State')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Maximum change per iteration
    ax = axes[1]
    max_changes = [np.max(np.abs(history_array[i] - history_array[i-1])) 
                   for i in range(1, len(history_array))]
    ax.plot(max_changes)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Max Value Change')
    ax.set_title('Convergence Rate')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def main():
    """Main function to run MDP exploration."""
    print("\n" + "=" * 70)
    print(" " * 15 + "MDP EXPLORATION FOR REINFORCEMENT LEARNING")
    print("=" * 70)
    
    # 1. Demonstrate Bellman Equations
    demonstrate_bellman_equations()
    
    # 2. Create GridWorld environment
    print("\n" + "=" * 70)
    print("CREATING GRIDWORLD ENVIRONMENT")
    print("=" * 70)
    env = GridWorld(size=(4, 4))
    print(f"Grid size: {env.rows}x{env.cols}")
    print(f"Number of states: {env.n_states}")
    print(f"Number of actions: {env.n_actions}")
    print(f"Actions: {env.actions}")
    print(f"Goal states: {env.goal_states}")
    print(f"Obstacle states: {env.obstacle_states}")
    
    # 3. Run and compare algorithms
    gamma = 0.99
    V_vi, policy_vi, V_pi, policy_pi = compare_algorithms(env, gamma)
    
    # 4. Visualize results
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)
    
    # Visualize optimal policy and values
    fig1 = env.visualize_grid(values=V_vi, policy=policy_vi, 
                             title=f"Optimal Policy & Values (γ={gamma})")
    plt.savefig('mdp_optimal_policy.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: mdp_optimal_policy.png")
    
    # Visualize convergence
    _, _, history_vi = MDPSolver.value_iteration(env, gamma)
    fig2 = visualize_convergence(history_vi, env)
    plt.savefig('mdp_convergence.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: mdp_convergence.png")
    
    # 5. Print optimal policy in readable format
    print("\n" + "=" * 70)
    print("OPTIMAL POLICY")
    print("=" * 70)
    for i in range(env.rows):
        row_str = ""
        for j in range(env.cols):
            state = (i, j)
            state_idx = env.state_to_index(state)
            action_idx = policy_vi[state_idx]
            arrow_map = {0: '↑', 1: '↓', 2: '←', 3: '→'}
            
            if state in env.goal_states:
                row_str += " G "
            elif state in env.obstacle_states:
                row_str += " X "
            else:
                row_str += f" {arrow_map[action_idx]} "
        print(row_str)
    
    # 6. Simulate an episode
    print("\n" + "=" * 70)
    print("SIMULATING AN EPISODE WITH OPTIMAL POLICY")
    print("=" * 70)
    
    current_state = (3, 0)  # Start at bottom-left
    print(f"Starting at: {current_state}")
    episode_length = 0
    max_steps = 20
    
    while not env.is_terminal(current_state) and episode_length < max_steps:
        state_idx = env.state_to_index(current_state)
        action_idx = policy_vi[state_idx]
        action = env.actions[action_idx]
        next_state = env.get_next_state(current_state, action)
        reward = env.get_reward(next_state)
        
        print(f"Step {episode_length + 1}: State {current_state} -> Action {action} -> Next State {next_state} (Reward: {reward:.2f})")
        
        current_state = next_state
        episode_length += 1
    
    print(f"\nEpisode finished in {episode_length} steps!")
    
    print("\n" + "=" * 70)
    print("MDP EXPLORATION COMPLETE!")
    print("=" * 70)
    print("\nKey Takeaways:")
    print("1. MDPs formalize sequential decision-making problems")
    print("2. Bellman equations provide recursive structure for computing values")
    print("3. Value Iteration and Policy Iteration both converge to optimal policy")
    print("4. The optimal policy maximizes expected cumulative reward")
    print("\nNext steps: Move to Q-Learning for environments with unknown dynamics!")
    
    plt.show()


if __name__ == "__main__":
    main()

