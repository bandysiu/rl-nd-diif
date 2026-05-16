# Dinaminio programavimo taikymas: Vertės iteracija FrozenLake aplinkoje

# Reikalingos bibliotekos
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

# Aplinkos paruošimas
env = gym.make("FrozenLake-v1", is_slippery=False)
env.reset()

# Vertės iteracijos algoritmas
def value_iteration(env, gamma=0.99, theta=1e-8):
    value_table = np.zeros(env.observation_space.n)
    policy = np.zeros(env.observation_space.n)
    P = env.unwrapped.P

    while True:
        delta = 0
        for state in range(env.observation_space.n):
            action_values = []
            for action in range(env.action_space.n):
                q_value = 0
                for prob, next_state, reward, done in P[state][action]:
                    q_value += prob * (reward + gamma * value_table[next_state])
                action_values.append(q_value)

            max_value = max(action_values)
            delta = max(delta, abs(value_table[state] - max_value))
            value_table[state] = max_value

        if delta < theta:
            break

    # Optimalios politikos sudarymas
    for state in range(env.observation_space.n):
        action_values = []
        for action in range(env.action_space.n):
            q_value = 0
            for prob, next_state, reward, done in P[state][action]:
                q_value += prob * (reward + gamma * value_table[next_state])
            action_values.append(q_value)
        policy[state] = np.argmax(action_values)

    return value_table, policy

# Vertės iteracijos vykdymas
value_table, optimal_policy = value_iteration(env)

print("Vertės funkcija:")
print(value_table.reshape(4, 4))  # Atvaizduojame 4x4 tinklelyje

print("\nOptimali politika (veiksmų indeksai):")
print(optimal_policy.reshape(4, 4))

# Politikos simbolinė vizualizacija
action_symbols = ['←', '↓', '→', '↑']
policy_symbols = [action_symbols[int(a)] for a in optimal_policy]
policy_grid = np.array(policy_symbols).reshape(4, 4)
print("\nPolitika simboliais:")
for row in policy_grid:
    print(' '.join(row))
