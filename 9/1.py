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

# Bibliotekos
import gym
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

# Aplinka
env = gym.make('CartPole-v1')  # be new_step_api, bet tikrinsim patys
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

# Q tinklas (jau esame išbandę)
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 24)
        self.fc2 = nn.Linear(24, 24)
        self.out = nn.Linear(24, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

# Modeliai
model = DQN(state_size, action_size)
target_model = DQN(state_size, action_size)
target_model.load_state_dict(model.state_dict())  
target_model.eval()  
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Optimizeris
criterion = nn.MSELoss()

# Hyperparametrai
episodes = 500 # galima keisti
gamma = 0.95 # galite padidinti gamma vertę (pvz.: iki 0.99)
epsilon = 1.0
epsilon_min = 0.01 # Jei norite, kad agentas vis tiek šiek tiek tyrinėtų net pabaigoje, galite šią reikšmę padidinti iki 0.1 arba 0.2. (bet čia nėra optimalus variantas)
epsilon_decay = 0.995
memory = deque(maxlen=2000)  # Jei jūsų aplinka yra sudėtinga, galite padidinti maxlen (pvz., 5000 arba 10000), kad atmintis talpintų daugiau patirčių.
batch_size = 64
all_rewards = []

# Mokymąsis
for e in range(episodes):
    # Reset – veikia su senom ir naujom versijom
    reset_result = env.reset()
    if isinstance(reset_result, tuple):
        state = reset_result[0]
    else:
        state = reset_result
    state = torch.FloatTensor(np.array(state))
    total_reward = 0

    for t in range(200):
        # epsilon-greedy veiksmų parinkimas
        if random.random() <= epsilon:
            action = random.randrange(action_size)
        else:
            with torch.no_grad():
                q_values = model(state)
                action = torch.argmax(q_values).item()
        step_result = env.step(action)
        if len(step_result) == 5:
            next_state, reward, terminated, truncated, _ = step_result
            done = terminated or truncated
        else:
            next_state, reward, done, _ = step_result
        next_state = torch.FloatTensor(np.array(next_state))

        # Patirties saugojimas
        memory.append((state, action, reward, next_state, done))
        state = next_state
        total_reward += reward

        if done:
            break

        # Mini-batch mokymas
        if len(memory) >= batch_size:
            batch = random.sample(memory, batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            states = torch.stack(states)
            next_states = torch.stack(next_states)
            actions = torch.LongTensor(actions).unsqueeze(1)
            rewards = torch.FloatTensor(rewards)
            dones = torch.FloatTensor(dones)

            q_targets = rewards + gamma * torch.max(target_model(next_states).detach(), dim=1)[0] * (1 - dones)

            optimizer.zero_grad()
            q_values = model(states).gather(1, actions)  # Calculate Q-values for the actions
            loss = criterion(q_values.squeeze(), q_targets)  # Compute the loss
            loss.backward()
            optimizer.step()

    epsilon = max(epsilon_min, epsilon_decay * epsilon)
    all_rewards.append(total_reward)

    # rezultatai, kas 20 epizodų
    if e % 20 == 0:
        target_model.load_state_dict(model.state_dict())  # Update target model every 20 episodes
        print(f"Epizodas {e}/{episodes}, Atlygis: {total_reward}, Epsilon: {epsilon:.4f}")

# Moving average funkcija
def moving_average(data, window=20):
    return np.convolve(data, np.ones(window)/window, mode='valid')

# Grafikas
plt.figure(figsize=(10, 5))
plt.plot(moving_average(all_rewards), label="Slankusis vidurkis")
plt.xlabel('Epizodas')
plt.ylabel('Atlygis')
plt.title('DQN mokymo pažanga (slankusis vidurkis)')
plt.grid()
plt.legend()
plt.show()