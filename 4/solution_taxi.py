import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

def train_sarsa(env, n_episodes, alpha, gamma, epsilon, epsilon_decay, epsilon_min, max_steps):
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    rewards_history = []

    for episode in range(1, n_episodes + 1):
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

            if np.random.rand() < epsilon:
                next_action = np.random.choice(n_actions)
            else:
                next_action = np.argmax(q_table[next_state])

            q_table[state, action] += alpha * (
                reward + gamma * q_table[next_state, next_action] - q_table[state, action]
            )

            state, action = next_state, next_action
            total_reward += reward

        rewards_history.append(total_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
    return rewards_history, q_table

env = gym.make('Taxi-v3')

print('Running Experiment 1: Aggressive Decay (0.4)...')
r1, q1 = train_sarsa(env, 2000, 0.1, 0.9, 1.0, 0.4, 0.01, 100)

print('Running Experiment 2: Gradual Decay (0.99)...')
r2, q2 = train_sarsa(env, 2000, 0.1, 0.9, 1.0, 0.99, 0.01, 100)

plt.figure(figsize=(10, 5))
def smooth(y, box_pts):
    box = np.ones(box_pts)/box_pts
    return np.convolve(y, box, mode='same')

plt.plot(smooth(r1, 50), label='Aggressive (0.4)')
plt.plot(smooth(r2, 50), label='Gradual (0.99)')
plt.axhline(y=0, color='r', linestyle='--', alpha=0.3)
plt.xlabel('Episodes')
plt.ylabel('Reward (smoothed)')
plt.title('SARSA Taxi-v3: Epsilon Decay Comparison')
plt.legend()
plt.grid(True)
plt.savefig('../4/taxi_comparison.png')
print('Results saved to taxi_comparison.png')