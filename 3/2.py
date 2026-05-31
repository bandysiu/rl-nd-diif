import matplotlib.pyplot as plt
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=True, render_mode=None)

# Hyperparameters
alpha = 0.01
gamma = 0.9
epsilon = 1.0
epsilon_decay = 0.999
epsilon_min = 0.01
max_steps = 100
n_sarsa_episodes = 5000 # Total number of SARSA episodes

n_states = env.observation_space.n
n_actions = env.action_space.n

q_table = np.zeros((n_states, n_actions))
rewards = []

holes = {5, 7, 11, 12}

for episode in range(1, n_sarsa_episodes + 1):
    state, _ = env.reset()
    total_reward = 0
    done = False

    if np.random.rand() < epsilon:
        action = np.random.choice(n_actions)
    else:
        action = np.argmax(q_table[state])

    step = 0

    while not done and step < max_steps:
        step += 1

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Reward shaping
        if next_state in holes:
            shaped_reward = -1
        elif reward == 1:
            shaped_reward = 1
        else:
            shaped_reward = -0.01

        if np.random.rand() < epsilon:
            next_action = np.random.choice(n_actions)
        else:
            next_action = np.argmax(q_table[next_state])

        # SARSA update
        q_table[state, action] += alpha * (
            shaped_reward + gamma * q_table[next_state, next_action] - q_table[state, action]
        )

        state, action = next_state, next_action
        total_reward += reward

    rewards.append(total_reward)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    if episode % 100 == 0: # Print average reward and epsilon every 100 episodes
        avg = np.mean(rewards[-100:])
        print(f"Episode {episode} | Avg Reward: {avg:.2f} | Epsilon: {epsilon:.3f}")

# Plot the learning curve after all episodes are complete
plt.figure(figsize=(10, 6))
plt.plot(rewards)
plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.title("SARSA Learning Curve")
plt.grid(True)
plt.show()

holes = {5, 7, 11, 12}
goal = 15

arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
holes = {5, 7, 11, 12}
goal = 15

policy_grid = np.full((4, 4), " ")

for s in range(16):
    row, col = divmod(s, 4)

    if s in holes:
        policy_grid[row, col] = "H"
    elif s == goal:
        policy_grid[row, col] = "G"
    else:
        policy_grid[row, col] = arrows[np.argmax(q_table[s])]

print("Max Q:", np.max(q_table))
print(policy_grid)
print(policy_grid)