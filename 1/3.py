import numpy as np
import gymnasium as gym
import random

# Aplinkos paruošimas
env = gym.make("FrozenLake-v1", is_slippery=False)

# Atsitiktinis pradinis taškas
def random_start_state():
    return random.randint(0, env.observation_space.n - 1)

# Vertės iteracijos algoritmas su atsitiktiniu pradžios tašku
def value_iteration_random_start(env, gamma=0.99, theta=1e-8):
    value_table = np.zeros(env.observation_space.n)
    policy = np.zeros(env.observation_space.n)
    P = env.unwrapped.P

    # Nustatome atsitiktinį pradžios tašką
    start_state = random_start_state()
    print(f"Pradinis taškas: {start_state}")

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

# Vertės iteracijos vykdymas su atsitiktiniu pradžios tašku
value_table, optimal_policy = value_iteration_random_start(env)

print("Vertės funkcija:")
print(value_table.reshape(4, 4))
print("\nOptimali politika (veiksmų indeksai):")
print(optimal_policy.reshape(4, 4))
