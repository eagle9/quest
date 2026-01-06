# 🤖 Reinforcement Learning: Learning Roadmap

This project tracks my journey from RL basics to Deep Reinforcement Learning.

---

## 📍 Phase 1: The Basics (Tabular RL)
*Goal: Understand the math without Neural Networks.*

- [ ] **Setup Environment**: Install `gymnasium`, `numpy`, and `matplotlib`.
- [ ] **Theory**: Study Markov Decision Processes (MDPs) and the Bellman Equation.
- [ ] **Project**: Implement **Q-Learning** for the `Taxi-v3` environment.
- [ ] **Evaluation**: Plot the "Total Reward per Episode" to see the agent learning.

## 📍 Phase 2: Scaling Up (Deep RL)
*Goal: Use Neural Networks to handle complex states.*

- [ ] **Library**: Choose a deep learning framework (PyTorch or TensorFlow).
- [ ] **Theory**: Understand "Experience Replay" and "Target Networks."
- [ ] **Project**: Implement a **DQN (Deep Q-Network)** for the `CartPole-v1` environment.
- [ ] **Challenge**: Try to solve `MountainCar-v0` (requires better exploration).

## 📍 Phase 3: Policy Gradients & Pro Methods
*Goal: Learn industry-standard algorithms.*

- [ ] **Theory**: Learn the difference between Value-based (DQN) and Policy-based methods.
- [ ] **Algorithm**: Study and implement **PPO (Proximal Policy Optimization)**.
- [ ] **Project**: Use **Stable Baselines3** to train an agent in a high-dimensional environment (e.g., Atari games or LunarLander).

---

## 🛠️ Tools & Libraries
* **Environment:** [Gymnasium](https://gymnasium.farama.org/)
* **RL Math:** [Sutton & Barto Textbook](http://incompleteideas.net/book/the-book-2nd.html)
* **Compute:** Jupyter Notebooks / PyTorch

## 📊 Success Metrics
1. **Convergence**: Does the reward stop increasing and stabilize?
2. **Efficiency**: How many episodes does the agent need to "solve" the environment?
3. **Generalization**: Can the agent handle slight changes in the environment?
