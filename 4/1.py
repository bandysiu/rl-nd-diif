import numpy as np
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
import numpy as np
import gym

env = gym.make("Taxi-v3")

n_states = env.observation_space.n
n_actions = env.action_space.n

# Hyperparameters
alpha = 0.1
gamma = 0.5
epsilon = 1.0
epsilon_decay = 0.4
epsilon_min = 0.01
max_steps = 100

# Q-table
q_table = np.random.uniform(low=-1, high=1, size=(n_states, n_actions))

rewards = []

# SARSA
for episode in range(1, 2001):
    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]

    total_reward = 0
    done = False
    action = np.random.choice(n_actions) if np.random.rand() < epsilon else np.argmax(q_table[state])

    step = 0
    while not done and step < max_steps:
        step += 1

        result = env.step(action)
        if len(result) == 5:
            next_state, reward, terminated, truncated, _ = result
            done = terminated or truncated
        else:
            next_state, reward, done, _ = result

        # print(f"State: {state}, Action: {action}, Reward: {reward}, Next State: {next_state}")

        next_action = np.random.choice(n_actions) if np.random.rand() < epsilon else np.argmax(q_table[next_state])

        q_table[state, action] += alpha * (
            reward + gamma * q_table[next_state, next_action] - q_table[state, action]
        )

        state, action = next_state, next_action
        total_reward += reward

    rewards.append(total_reward)
    epsilon = max(epsilon * epsilon_decay, epsilon_min)

    if episode % 100 == 0:
        avg = np.mean(rewards[-100:])
        print(f"Episode {episode} | Total Reward: {total_reward} | Avg Reward: {avg:.2f}")

print(len(rewards))

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("SARSA Training: Reward per Episode") #pavadinimus galite keisti į lietuviškus :)
plt.grid(True)
plt.show()