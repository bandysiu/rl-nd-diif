import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Sukuriame FrozenLake aplinką
env = gym.make("FrozenLake-v1", is_slippery=True, render_mode=None)

# SARSA Hyperparameters
alpha = 0.1          # learning rate
gamma = 0.99         # discount factor
epsilon = 1.0        # exploration rate
epsilon_decay = 0.999
epsilon_min = 0.01
max_steps = 100
n_sarsa_episodes = 5000  # Total training episodes

n_states = env.observation_space.n
n_actions = env.action_space.n

# Initialize Q-table
q_table = np.zeros((n_states, n_actions))
rewards_history = []

# Hole and Goal indices
holes = {5, 7, 11, 12}
goal = 15

# SARSA Training
print(f"Starting SARSA training for {n_sarsa_episodes} episodes...")

for episode in range(1, n_sarsa_episodes + 1):
    state, _ = env.reset()
    total_reward = 0
    done = False

    # Choose action using epsilon-greedy
    if np.random.rand() < epsilon:
        action = np.random.choice(n_actions)
    else:
        action = np.argmax(q_table[state])

    step = 0
    while not done and step < max_steps:
        step += 1

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Reward shaping (inspired by the task description and example)
        if terminated and next_state in holes:
            shaped_reward = -1
        elif terminated and next_state == goal:
            shaped_reward = 1
        else:
            shaped_reward = -0.01

        # Choose next action (epsilon-greedy)
        if np.random.rand() < epsilon:
            next_action = np.random.choice(n_actions)
        else:
            next_action = np.argmax(q_table[next_state])

        # SARSA update: Q(s,a) = Q(s,a) + alpha * [R + gamma * Q(s',a') - Q(s,a)]
        q_table[state, action] += alpha * (
            shaped_reward + gamma * q_table[next_state, next_action] - q_table[state, action]
        )

        state, action = next_state, next_action
        total_reward += reward

    rewards_history.append(total_reward)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # Console logging every 100 episodes
    if episode % 100 == 0:
        avg_reward = np.mean(rewards_history[-100:])
        print(f"Episode {episode} | Avg Reward: {avg_reward:.2f} | Epsilon: {epsilon:.3f}")

print("Training completed.")

# Generate the learning curve plot
plt.figure(figsize=(10, 6))
plt.plot(rewards_history)
plt.xlabel("Episodes")
plt.ylabel("Reward (Raw)")
plt.title("SARSA Learning Curve (FrozenLake-v1)")
plt.grid(True)
plt.savefig("sarsa_learning_curve.png")
print("Learning curve plot saved as 'sarsa_learning_curve.png'.")

# Display Optimal Policy
arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
policy_grid = np.full((4, 4), " ", dtype=object)

for s in range(n_states):
    row, col = divmod(s, 4)
    if s in holes:
        policy_grid[row, col] = "H"
    elif s == goal:
        policy_grid[row, col] = "G"
    else:
        policy_grid[row, col] = arrows[np.argmax(q_table[s])]

print("\nOptimal Policy derived from SARSA:")
print(policy_grid)

# Final performance evaluation
success_count = 0
test_episodes = 1000
for _ in range(test_episodes):
    state, _ = env.reset()
    done = False
    while not done:
        action = np.argmax(q_table[state])
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        if reward == 1:
            success_count += 1
print(f"\nFinal Test Accuracy (over {test_episodes} episodes): {success_count/test_episodes:.2f}")
