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

!pip install gym
!pip install torch

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gym

# Sukurkite politika tinklą
class PolicyNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        
    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = self.fc2(x)
        return x

# REINFORCE agentas ->sukuriam jį ir jo komponentus
class REINFORCEAgent:
    def __init__(self, env, input_size, hidden_size, output_size, lr=0.01):
        self.env = env
        self.policy = PolicyNetwork(input_size, hidden_size, output_size)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = 0.99

    def get_action(self, state):
        state = torch.tensor(state, dtype=torch.float32)
        logits = self.policy(state)
        probs = torch.softmax(logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob

    def discount_rewards(self, rewards):
        discounted_rewards = []
        running_reward = 0
        for r in reversed(rewards):
            running_reward = r + self.gamma * running_reward
            discounted_rewards.insert(0, running_reward)
        return discounted_rewards

    def update_policy(self, rewards, log_probs):
        discounted_rewards = self.discount_rewards(rewards)
        discounted_rewards = torch.tensor(discounted_rewards, dtype=torch.float32)
        log_probs = torch.stack(log_probs)  # Išdėlioti log_probs į tensorį

        # Atlikti atnaujinimus tik vieną kartą per epizodą
        loss = -torch.sum(log_probs * discounted_rewards)  # REINFORCE tikslas

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

# Treniruojam
def train_agent(agent, episodes):
    for episode in range(episodes):
        state = agent.env.reset()  # Gauti tik būseną
        episode_rewards = []
        log_probs = []

        done = False
        while not done:
            action, log_prob = agent.get_action(state)
            next_state, reward, done, info = agent.env.step(action)  # Atitraukti 'done', 'reward' ir 'info'
            episode_rewards.append(reward)
            log_probs.append(log_prob)
            state = next_state
        
        agent.update_policy(episode_rewards, log_probs)

        if episode % 100 == 0:
            print(f"Epizodas {episode}/{episodes}, Atlygis: {sum(episode_rewards)}")

# Sukurti agentą ir pradėti treniravimą
env = gym.make('CartPole-v1')  # Sukurkite aplinką
input_size = env.observation_space.shape[0]
hidden_size = 128
output_size = env.action_space.n

agent = REINFORCEAgent(env, input_size, hidden_size, output_size)
train_agent(agent, episodes=1000)