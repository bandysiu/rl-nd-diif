# Dinaminio programavimo taikymas: Vertės iteracija FrozenLake aplinkoje
# RL Homework - Value Iteration in FrozenLake

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

# 1. Aplinkos paruošimas (Environment Setup)
# Sukuriama „FrozenLake“ aplinka, kurioje agentas turi pereiti ledinį ežerą be patekimo į duobes.
# is_slippery=False nustato deterministinę aplinką.
env = gym.make("FrozenLake-v1", is_slippery=False)
env.reset()

# 2. Vertės iteracijos algoritmas (Value Iteration Algorithm)
def value_iteration(env, gamma=0.99, theta=1e-8):
    # Pradinės vertės
    value_table = np.zeros(env.observation_space.n)
    
    # Prieiga prie aplinkos modelio (transition probabilities and rewards)
    # Gymnasium aplinkose P pasiekiamas per unwrapped
    P = env.unwrapped.P

    # 3. Vertės atnaujinimo ciklas (Value Update Process)
    iteration = 0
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

        iteration += 1
        if delta < theta:
            # print(f"Konvergencija pasiekta po {iteration} iteracijų.")
            break

    # 4. Optimalios politikos sudarymas (Deriving the Optimal Policy)
    policy = np.zeros(env.observation_space.n)
    for state in range(env.observation_space.n):
        action_values = []
        for action in range(env.action_space.n):
            q_value = 0
            for prob, next_state, reward, done in P[state][action]:
                q_value += prob * (reward + gamma * value_table[next_state])
            action_values.append(q_value)
        policy[state] = np.argmax(action_values)

    return value_table, policy

# 5. Vertės iteracijos vykdymas ir rezultatų spausdinimas
print("--- Vertės iteracijos vykdymas ---")
gamma = 0.99
value_table, optimal_policy = value_iteration(env, gamma=gamma)

print(f"\nVertės funkcija (gamma={gamma}):")
print(value_table.reshape(4, 4))

print("\nOptimali politika (veiksmų indeksai):")
print(optimal_policy.reshape(4, 4))

# 6. Politikos vizualizacija simboliais (Policy Visualization)
# ← – eiti į kairę (0)
# ↓ – eiti žemyn (1)
# → – eiti į dešinę (2)
# ↑ – eiti aukštyn (3)
action_symbols = ['←', '↓', '→', '↑']
policy_symbols = [action_symbols[int(a)] for a in optimal_policy]
policy_grid = np.array(policy_symbols).reshape(4, 4)

print("\nPolitika simboliais:")
for row in policy_grid:
    print(' '.join(row))

# Papildomai: Eksperimentavimas su skirtingais gamma (iš 2.py)
print("\n--- Eksperimentavimas su skirtingomis gamma reikšmėmis ---")
gamma_values = [0.5, 0.9, 0.99]
for g in gamma_values:
    vt, op = value_iteration(env, gamma=g)
    print(f"Gamma = {g}, Vidutinė vertė: {np.mean(vt):.4f}")

print("\nIšvada: Vertės iteracija sėkmingai rado optimalią politiką.")
