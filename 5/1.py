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

import gym
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import random
from collections import deque

# Sukuriama CartPole-v1 aplinka
env = gym.make('CartPole-v1')

# Aplinkos būsena (4) ir veiksmų skaičius (2)
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

# Hiperparametrai
batch_size = 32
learning_rate = 0.001
gamma = 0.99  # Nuolaidos koeficientas
epsilon = 1.0  # Tyrinėjimo pradžia (exploration)
epsilon_decay = 0.995
epsilon_min = 0.01

# (replay memory)
memory = deque(maxlen=2000)

# Paprastas neuroninis tinklas Q reikšmėms numatyti (prognozuojamam atlygiui, kurį matai prieš rezultatus)
model = tf.keras.Sequential([
    tf.keras.Input(shape=(state_size,)),
    layers.Dense(24, activation='relu'),
    layers.Dense(24, activation='relu'),
    layers.Dense(action_size, activation='linear')  # Išėjimas – Q reikšmės kiekvienam veiksmui
])

# Optimizatorius tinklo svorių atnaujinimui
optimizer = tf.keras.optimizers.Adam(learning_rate)

def select_action(state):
    if np.random.rand() <= epsilon:
        return env.action_space.sample()  # Atsitiktinis veiksmas (exploration)
    else:
        q_values = model.predict(np.expand_dims(state, axis=0), verbose=0)
        return np.argmax(q_values[0])  # Geriausias veiksmas pagal tinklą (exploitation)

def store_experience(state, action, reward, next_state, done):
    memory.append((state, action, reward, next_state, done))

def train_model():
    if len(memory) < batch_size:
        return

    batch = random.sample(memory, batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)

    states = np.array(states)
    next_states = np.array(next_states)
    actions = np.array(actions)
    rewards = np.array(rewards)
    dones = np.array(dones)

    # Q reikšmių prognozės
    q_values = model.predict(states, verbose=0)
    q_values_next = model.predict(next_states, verbose=0)

    # Bellmano lygtis Q reikšmių atnaujinimui
    for i in range(batch_size):
        if dones[i]:
            q_values[i][actions[i]] = rewards[i]
        else:
            q_values[i][actions[i]] = rewards[i] + gamma * np.max(q_values_next[i])

    # Tinklo mokymas
    with tf.GradientTape() as tape:
        q_values_pred = model(states)
        loss = tf.reduce_mean(tf.square(q_values_pred - q_values))

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

episodes = 100
for e in range(episodes):
    state = env.reset()
    total_reward = 0
    done = False

    while not done:
        action = select_action(state)
        next_state, reward, done, _ = env.step(action)
        total_reward += reward

        store_experience(state, action, reward, next_state, done)
        train_model()
        state = next_state

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    print(f"Epizodas {e}/{episodes}, Sukauptas atlygis: {total_reward}, Epsilon: {epsilon:.4f}")

env.close()
