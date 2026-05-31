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
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.fc1 = nn.Linear(s_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, a_dim)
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
    def __len__(self): return len(self.buffer)

def train_dqn(batch_size):
    env = gym.make('CartPole-v1')
    policy_net = DQN(4, 2)
    target_net = DQN(4, 2)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = optim.Adam(policy_net.parameters(), lr=0.001)
    memory = ReplayBuffer(10000)
    epsilon = 1.0
    rewards = []
    for e in range(150):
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
                target_q = rr + 0.99 * next_q * (1 - dd)
                loss = F.mse_loss(curr_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        rewards.append(tr)
        epsilon = max(0.01, epsilon * 0.99)
        if e % 10 == 0: target_net.load_state_dict(policy_net.state_dict())
    return rewards

print('Running Batch Size 16...')
r16 = train_dqn(16)
print('Running Batch Size 128...')
r128 = train_dqn(128)

plt.figure()
plt.plot(r16, label='Batch 16')
plt.plot(r128, label='Batch 128')
plt.legend()
plt.savefig('../9/batch_comparison.png')
print('Done')