import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n_arms = 10
n_steps = 1000
true_means = np.random.normal(0, 1, n_arms)

def run_epsilon_greedy(epsilon=0.1):
    q = np.zeros(n_arms)
    n = np.zeros(n_arms)
    avg_rewards = []
    total_reward = 0
    for i in range(1, n_steps + 1):
        if np.random.rand() < epsilon: action = np.random.randint(n_arms)
        else: action = np.argmax(q)
        reward = np.random.normal(true_means[action], 1)
        n[action] += 1
        q[action] += (reward - q[action]) / n[action]
        total_reward += reward
        avg_rewards.append(total_reward / i)
    return avg_rewards

def run_ucb(c=2.0):
    q = np.zeros(n_arms)
    n = np.zeros(n_arms)
    avg_rewards = []
    total_reward = 0
    for i in range(1, n_steps + 1):
        if i <= n_arms: action = i - 1
        else:
            ucb_values = q + c * np.sqrt(np.log(i) / (n + 1e-9))
            action = np.argmax(ucb_values)
        reward = np.random.normal(true_means[action], 1)
        n[action] += 1
        q[action] += (reward - q[action]) / n[action]
        total_reward += reward
        avg_rewards.append(total_reward / i)
    return avg_rewards

print('Running Epsilon-Greedy...')
r_eps = run_epsilon_greedy(0.1)
print('Running UCB...')
r_ucb = run_ucb(2.0)

plt.figure(figsize=(10, 5))
plt.plot(r_eps, label='Epsilon-Greedy (0.1)')
plt.plot(r_ucb, label='UCB (c=2.0)')
plt.axhline(y=np.max(true_means), color='r', linestyle='--', label='Optimal')
plt.xlabel('Steps')
plt.ylabel('Average Reward')
plt.title('Multi-Armed Bandit Strategy Comparison')
plt.legend()
plt.grid()
plt.savefig('../8/bandit_comparison.png')
print('Done')