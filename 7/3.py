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

pip install stable-baselines3

import gymnasium
print(gymnasium.__version__)

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# Kuriam naują aplinką
def make_env():
    return gym.make("CartPole-v1")

# Vektorizuota aplinka 
env = DummyVecEnv([make_env])

# Modelio kūrimas ir mokymas
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)

# Modelio testavimas
obs = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs)
    obs, reward, done, info = env.step(action)  # Adjusted to 4 values
    if done:
        obs = env.reset()