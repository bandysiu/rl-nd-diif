import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, action_size)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def add(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))
    def sample(self, n):
        batch = random.sample(self.buffer, n)
        s, a, r, ns, d = zip(*batch)
        return torch.FloatTensor(np.array(s)), torch.LongTensor(a), torch.FloatTensor(r), torch.FloatTensor(np.array(ns)), torch.FloatTensor(d)
    def __len__(self):
        return len(self.buffer)

def train_dqn(env_name, episodes=100, lr=0.001, gamma=0.99, batch_size=64, epsilon_decay=0.995):
    env = gym.make(env_name)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    policy_net = DQN(state_size, action_size)
    target_net = DQN(state_size, action_size)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    memory = ReplayBuffer(10000)
    epsilon = 1.0
    rewards = []
    for e in range(episodes):
        s, _ = env.reset()
        tr = 0
        done = False
        while not done:
            if random.random() < epsilon: a = env.action_space.sample()
            else:
                with torch.no_grad(): a = policy_net(torch.FloatTensor(s)).argmax().item()
            ns, r, t, trc, _ = env.step(a)
            done = t or trc
            memory.add(s, a, r, ns, done)
            s, tr = ns, tr + r
            if len(memory) >= batch_size:
                ss, aa, rr, nss, dd = memory.sample(batch_size)
                curr_q = policy_net(ss).gather(1, aa.unsqueeze(1)).squeeze(1)
                with torch.no_grad(): next_q = target_net(nss).max(1)[0]
                target_q = rr + gamma * next_q * (1 - dd)
                loss = F.mse_loss(curr_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        rewards.append(tr)
        epsilon = max(0.01, epsilon * epsilon_decay)
        if e % 10 == 0: target_net.load_state_dict(policy_net.state_dict())
        if (e+1) % 20 == 0: print('Episode ' + str(e+1) + ', Reward: ' + str(tr))
    return rewards

print('Exp 1: Decay 0.95')
r1 = train_dqn('CartPole-v1', episodes=100, epsilon_decay=0.95)
print('Exp 2: Decay 0.995')
r2 = train_dqn('CartPole-v1', episodes=100, epsilon_decay=0.995)

plt.figure()
plt.plot(r1, label='0.95')
plt.plot(r2, label='0.995')
plt.legend()
plt.savefig('../5/dqn_comparison.png')
print('Done')