# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Tyrinėjimo ir eksploatavimo strategijų palyginimas: ε-greedy, UCB ir Thompson Sampling

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Bendrai naudojami parametrai
n_arms = 10
n_steps = 1000

# Tikrieji atlygio vidurkiai (naudojama ε-greedy ir UCB)
true_means = np.random.normal(0, 1, n_arms)

# Tikros sėkmės tikimybės (naudojama Thompson Sampling)
true_probs = np.random.beta(2, 5, n_arms)

# ε-greedy

def run_epsilon_greedy(epsilon=0.1):
    q_values = np.zeros(n_arms)
    counts = np.zeros(n_arms)
    rewards = []

    for step in range(n_steps):
        if np.random.rand() < epsilon:
            action = np.random.randint(n_arms)
        else:
            action = np.argmax(q_values)

        reward = np.random.normal(true_means[action], 1)
        counts[action] += 1
        q_values[action] += (reward - q_values[action]) / counts[action]
        rewards.append(reward)

    return rewards

# UCB

def run_ucb():
    q_values = np.zeros(n_arms)
    counts = np.zeros(n_arms)
    rewards = []

    for step in range(n_steps):
        if 0 in counts:
            action = np.argmin(counts)
        else:
            ucb_values = q_values + np.sqrt(2 * np.log(step + 1) / counts)
            action = np.argmax(ucb_values)

        reward = np.random.normal(true_means[action], 1)
        counts[action] += 1
        q_values[action] += (reward - q_values[action]) / counts[action]
        rewards.append(reward)

    return rewards

# Thompson Sampling (Bernoulli atvejis)

def run_thompson_sampling():
    successes = np.zeros(n_arms)
    failures = np.zeros(n_arms)
    rewards = []

    for step in range(n_steps):
        theta_samples = np.random.beta(successes + 1, failures + 1)
        action = np.argmax(theta_samples)

        reward = np.random.binomial(1, true_probs[action])
        rewards.append(reward)

        if reward == 1:
            successes[action] += 1
        else:
            failures[action] += 1

    return rewards

# Paleidimas ir palyginimas
rewards_eps = run_epsilon_greedy(epsilon=0.1)
rewards_ucb = run_ucb()
rewards_thompson = run_thompson_sampling()

# Braižymas
plt.figure(figsize=(12, 6))
plt.plot(np.cumsum(rewards_eps) / (np.arange(n_steps) + 1), label="ε-greedy")
plt.plot(np.cumsum(rewards_ucb) / (np.arange(n_steps) + 1), label="UCB")
plt.plot(np.cumsum(rewards_thompson) / (np.arange(n_steps) + 1), label="Thompson Sampling")
plt.xlabel("Žingsniai")
plt.ylabel("Vidutinis atlygis")
plt.title("Tyrinėjimo ir eksploatavimo strategijų palyginimas")
plt.legend()
plt.grid(True)
plt.show()