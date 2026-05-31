import numpy as np
import gymnasium as gym

# Sukuriame deterministinę FrozenLake aplinką
env = gym.make("FrozenLake-v1", is_slippery=False)

# Parametrai
gamma = 0.99          # nuolaidos koeficientas
theta = 1e-8          # tikslumas
V = np.zeros(env.observation_space.n)  # pradinis vertinimas

# Verčių iteracija
def value_iteration():
    iteration = 0
    while True:
        delta = 0
        for state in range(env.observation_space.n):
            v = V[state]
            action_values = []

            # FrozenLake-v1 env.P[state][action] grąžina [(prob, next_state, reward, terminated)]
            for action in range(env.action_space.n):
                total = 0
                for prob, next_state, reward, terminated in env.unwrapped.P[state][action]:
                    total += prob * (reward + gamma * V[next_state] * (not terminated))
                action_values.append(total)

            V[state] = max(action_values)
            delta = max(delta, abs(v - V[state]))

        iteration += 1
        print(f"Iteration {iteration}, Delta: {delta:.6f}")
        if delta < theta:
            break

# Paleidžiame vertės iteraciją
value_iteration()

# Išskaičiuojame optimalią politiką
policy = np.zeros(env.observation_space.n, dtype=int)
for state in range(env.observation_space.n):
    action_values = []
    for action in range(env.action_space.n):
        total = 0
        for prob, next_state, reward, terminated in env.unwrapped.P[state][action]:
            total += prob * (reward + gamma * V[next_state] * (not terminated))
        action_values.append(total)
    policy[state] = np.argmax(action_values)

# Atvaizduojame politiką
print("\nOptimal Policy (0 = left, 1 = down, 2 = right, 3 = up):")
print(policy.reshape((4, 4)))
