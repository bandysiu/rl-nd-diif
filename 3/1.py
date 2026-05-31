!pip install gymnasium
import gymnasium as gym
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

def monte_carlo_prediction(env, policy, n_episodes=1000, gamma=0.99):
    returns_sum = defaultdict(float)
    returns_count = defaultdict(int)
    V = defaultdict(float)

    for _ in range(n_episodes):
        episode = []
        state, _ = env.reset()
        done = False

        while not done:
            action = policy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode.append((state, reward))
            state = next_state

        G = 0
        visited_states = set()
        for t in reversed(range(len(episode))):
            state_t, reward_t = episode[t]
            G = gamma * G + reward_t
            if state_t not in visited_states:
                returns_sum[state_t] += G
                returns_count[state_t] += 1
                V[state_t] = returns_sum[state_t] / returns_count[state_t]
                visited_states.add(state_t)

    return V

env = gym.make("FrozenLake-v1", is_slippery=True, render_mode=None)

def greedy_policy(state):
    # Simple right/down strategy for FrozenLake 4x4
    row, col = divmod(state, 4)
    if col < 3:
        return 2  # Move right
    elif row < 3:
        return 1  # down
    else:
        return 0  # left (atsarginis atvejis)
def good_policy(state):
    path = {
        0: 2,
        1: 2,
        2: 1,
        6: 1,
        10: 1,
        14: 2
    }
    return path.get(state, 0)


def test_policy(env, policy, n=1000):
    success = 0

    for _ in range(n):
        state, _ = env.reset()
        done = False

        while not done:
            action = policy(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        success += reward

    print(f"Politika pasiekė tikslą/Policy reached the goal {success} kartus iš/that many times {n}")


test_policy(env, greedy_policy)

V = monte_carlo_prediction(env, greedy_policy, n_episodes=1000)

grid = np.zeros((4, 4))

for s, v in V.items():
    row, col = divmod(s, 4)
    grid[row, col] = round(v, 2)

print("Monte Carlo vertės:")
print(grid)

env = gym.make("FrozenLake-v1", is_slippery=False, render_mode=None)

# Atsitiktinė politika
def random_policy(state):
    return env.action_space.sample()

# Apskaičiuojame kiekvienos būsenos vertes
V = monte_carlo_prediction(env, random_policy, n_episodes=50000)

# Parodome reikšmes Matricoje
grid = np.zeros((4, 4))
for s, v in V.items():
    row, col = divmod(s, 4)
    grid[row, col] = round(v, 2)

print("Monte Karlo vertės:")
print(grid)

import seaborn as sns

plt.figure(figsize=(6, 5))
sns.heatmap(grid, annot=True, cmap="YlGnBu", linewidths=0.5)
plt.title("Būsenų reikšmės/State values (Monte Carlo)")
plt.show()

