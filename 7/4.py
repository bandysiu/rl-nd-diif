Šiame laboratoriniame darbe analizuosite, kaip skirtingos Target KL reikšmės veikia TRPO algoritmo mokymąsi. Modelis kelis kartus apmokomas naudojant skirtingus parametrus, apskaičiuojamas vidutinis reward ir nubraižomas rezultatų grafikas. Tikslas – palyginti, kuri Target KL reikšmė leidžia agentui mokytis stabiliausiai ir pasiekti geriausią rezultatą/In this laboratory work, you will analyze how different Target KL values affect TRPO algorithm training. The model is trained multiple times using different parameters, the mean reward is calculated, and a results graph is plotted. The goal is to compare which Target KL value allows the agent to learn most stably and achieve the best performance.

!pip install stable-baselines3 sb3-contrib gymnasium[classic-control] -q

import gymnasium as gym
import matplotlib.pyplot as plt
from sb3_contrib import TRPO
from stable_baselines3.common.evaluation import evaluate_policy

ENV_NAME = "CartPole-v1"

LEARNING_RATE = 0.001    # try 0.0003, 0.001
GAMMA = 0.99             # try: 0.90, 0.95, 0.99
N_STEPS = 512            # try: 256, 512, 1024
BATCH_SIZE = 64          # try: 32, 64, 128
TARGET_KL = 0.01         # try: 0.005, 0.01, 0.05

TOTAL_TIMESTEPS = 20000

env = gym.make(ENV_NAME)

model = TRPO(
    "MlpPolicy",
    env,
    learning_rate=LEARNING_RATE,
    gamma=GAMMA,
    n_steps=N_STEPS,
    batch_size=BATCH_SIZE,
    target_kl=TARGET_KL,
    verbose=0
)

model.learn(total_timesteps=TOTAL_TIMESTEPS)

mean_reward, std_reward = evaluate_policy(
    model,
    env,
    n_eval_episodes=10
)

print("TRPO rezultatai")
print("Mean reward:", mean_reward)
print("Std reward:", std_reward)

env.close()

target_kl_values = [0.005, 0.01, 0.05]
results = []

for kl in target_kl_values:
    env = gym.make("CartPole-v1")

    model = TRPO(
        "MlpPolicy",
        env,
        learning_rate=0.001,
        gamma=0.99,
        n_steps=512,
        batch_size=64,
        target_kl=kl,
        verbose=0
    )

    model.learn(total_timesteps=10000)

    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
    results.append(mean_reward)

    print(f"Target KL: {kl}, Mean reward: {mean_reward}")

    env.close()

plt.plot(target_kl_values, results, marker="o")
plt.xlabel("Target KL")
plt.ylabel("Mean reward")
plt.title("TRPO: Target KL įtaka rezultatui/Effect of KL divergence on the result")
plt.grid()
plt.show()

