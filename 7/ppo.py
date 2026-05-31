Šiame laboratoriniame darbe stebėsite, kaip PPO algoritmo hyperparametrai veikia agento mokymosi stabilumą ir galutinį rezultatą. Keisite learning rate, clip range, epoch skaičių ir kitus parametrus bei analizuosite, kaip jie keičia reward reikšmes. Taip pat stebėsite, ar agentas mokosi stabiliai, ar reward kreivėje atsiranda dideli svyravimai. Laboratorinio darbo tikslas – suprasti, kaip hyperparametrai veikia PPO algoritmo efektyvumą ir stabilumą.In this lab work, you will observe how PPO algorithm hyperparameters affect the agent’s learning stability and final performance. You will modify learning rate, clip range, number of epochs, and other parameters while analyzing how they influence reward values. You will also observe whether the agent learns stably or if large fluctuations appear in the reward curve. The goal of this laboratory work is to understand how hyperparameters affect the efficiency and stability of the PPO algorithm.

!pip install stable-baselines3 sb3-contrib gymnasium[classic-control] -q

import gymnasium as gym
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

ENV_NAME = "CartPole-v1"

LEARNING_RATE = 0.0003   # try: 0.0001, 0.0003, 0.001
GAMMA = 0.99             # try: 0.90, 0.95, 0.99
N_STEPS = 512            # try: 128, 256, 512, 1024
BATCH_SIZE = 64          # try: 32, 64, 128
N_EPOCHS = 10            # try: 3, 5, 10
CLIP_RANGE = 0.2         # try: 0.1, 0.2, 0.3

TOTAL_TIMESTEPS = 20000

env = gym.make(ENV_NAME)

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=LEARNING_RATE,
    gamma=GAMMA,
    n_steps=N_STEPS,
    batch_size=BATCH_SIZE,
    n_epochs=N_EPOCHS,
    clip_range=CLIP_RANGE,
    verbose=0
)

model.learn(total_timesteps=TOTAL_TIMESTEPS)

mean_reward, std_reward = evaluate_policy(
    model,
    env,
    n_eval_episodes=10
)

print("PPO rezultatai")
print("Mean reward:", mean_reward)
print("Std reward:", std_reward)

env.close()

plt.plot(learning_rates, results, marker="o")
plt.xlabel("Learning rate")
plt.ylabel("Mean reward")
plt.title("PPO: learning rate įtaka rezultatui/affect to the result")
plt.grid()
plt.show()
