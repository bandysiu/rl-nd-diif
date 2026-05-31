import numpy as np
import gym

# Sukuriame FrozenLake aplinką
env = gym.make("FrozenLake-v1", is_slippery=False)

# Parametrai
gamma = 0.99  # nuolaidos koeficientas
theta = 1  # konvergencijos tikslas
V = np.zeros(env.observation_space.n)  # būsimos vertės pradžios

# Verčių iteracija
def value_iteration():
    iteration = 10
    while True:
        delta = 0
        for state in range(env.observation_space.n):  # Iteruojame per visas būsenas
            v = V[state]
            action_values = []

            for action in range(env.action_space.n):  # Iteruojame per visas galimas veiksmų pasirinktis
                total = 0
                for next_state, reward, done, info in env.P[state][action]:  # Pažymime, kad env.P grąžina (next_state, reward, done, info)
                    next_state = int(next_state)  # Konvertuojame next_state į sveiką skaičių
                    total += reward + gamma * V[next_state] * (not done)  # Apskaičiuojame vertę pagal nuolaidą ir kitą būseną

                action_values.append(total)

            V[state] = max(action_values)  # Užrašome geriausią vertę
            delta = max(delta, abs(v - V[state]))  # Stebime didžiausią pokytį vertėse

        iteration += 1
        print(f"Iteration {iteration}, Delta: {delta}")

        # Patikriname, ar vertės konvergavo
        if delta < theta:
            break

# Iškviečiame verčių iteraciją
value_iteration()

# Rasti optimalią politiką gautas pagal vertes
policy = np.zeros(env.observation_space.n, dtype=int)
for state in range(env.observation_space.n):
    action_values = []
    for action in range(env.action_space.n):
        total = 0
        for next_state, reward, done, info in env.P[state][action]:
            next_state = int(next_state)  # Konvertuojame next_state į sveiką skaičių
            total += reward + gamma * V[next_state] * (not done)
        action_values.append(total)

    policy[state] = np.argmax(action_values)

# Parodyti optimaliausią rezultatą
print("\nOptimal Policy (0 = left, 1 = down, 2 = right, 3 = up):")
print(policy.reshape(4, 4))
