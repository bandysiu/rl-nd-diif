Šioje užduotyje lyginsite skirtingus Multi-Armed Bandit algoritmus ir stebėsite jų veikimą. Agentas pasirenka veiksmą, gauna atlygį ir mokosi iš savo patirties. Pagrindinis tikslas – suprasti tyrinėjimo ir išnaudojimo kompromisą. Grafike matysite, kaip algoritmai mokosi laikui bėgant ir kaip keičiasi vidutinis atlygis. Keičiant epsilon reikšmę, UCB parametrą, žingsnių skaičių ar atlygio reikšmes, galėsite stebėti skirtingą algoritmų elgesį, stabilumą ir mokymosi efektyvumą.

# Exploration vs Exploitation Comparison
# ε-greedy vs UCB vs Thompson Sampling

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Simulated rewards
true_rewards = [1.0, 1.5, 2.0]

# Number of steps
n_steps = 10

# ε-greedy

def epsilon_greedy(epsilon=0.01):
    rewards = []
    q_values = np.zeros(len(true_rewards))
    counts = np.zeros(len(true_rewards))

    for step in range(n_steps):

        if np.random.rand() < epsilon:
            action = np.random.randint(len(true_rewards))
        else:
            action = np.argmax(q_values)

        reward = np.random.normal(true_rewards[action], 1)

        counts[action] += 1
        q_values[action] += (reward - q_values[action]) / counts[action]

        rewards.append(reward)

    return rewards

# UCB

def ucb(c=1):
    rewards = []
    q_values = np.zeros(len(true_rewards))
    counts = np.ones(len(true_rewards))

    for step in range(n_steps):

        ucb_values = q_values + c * np.sqrt(np.log(step + 1 + 1e-5) / counts)

        action = np.argmax(ucb_values)

        reward = np.random.normal(true_rewards[action], 1)

        counts[action] += 1
        q_values[action] += (reward - q_values[action]) / counts[action]

        rewards.append(reward)

    return rewards

# Thompson Sampling

def thompson_sampling():
    rewards = []

    successes = np.ones(len(true_rewards))
    failures = np.ones(len(true_rewards))

    for step in range(n_steps):

        theta = np.random.beta(successes, failures)

        action = np.argmax(theta)

        reward = np.random.normal(true_rewards[action], 1)

        rewards.append(reward)

        if reward > 1:
            successes[action] += 2
        else:
            failures[action] += 1

    return rewards

# Run all of the algorithms

rewards_eps = epsilon_greedy(epsilon=0.1)
rewards_ucb = ucb(c=2)
rewards_th = thompson_sampling()

# Compare results

plt.figure(figsize=(10,6))

plt.plot(np.cumsum(rewards_eps) / (np.arange(n_steps) + 1),
         label="ε-greedy")

plt.plot(np.cumsum(rewards_ucb) / (np.arange(n_steps) + 1),
         label="UCB")

plt.plot(np.cumsum(rewards_th) / (np.arange(n_steps) + 1),
         label="Thompson Sampling")

plt.xlabel("Steps")
plt.ylabel("Average Reward")
plt.title("Exploration vs Exploitation Strategy Comparison")

plt.legend()
plt.grid(True)

plt.show()