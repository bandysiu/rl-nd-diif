import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

def compute_returns(rewards, gamma):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns)
    return (returns - returns.mean()) / (returns.std() + 1e-9)

class PolicyNet(nn.Module):
    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s_dim, 128), nn.ReLU(), nn.Linear(128, a_dim), nn.Softmax(dim=-1))
    def forward(self, x): return self.net(x)

def train_reinforce(lr, gamma, episodes=300):
    env = gym.make('CartPole-v1')
    policy = PolicyNet(env.observation_space.shape[0], env.action_space.n)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    rewards_history = []
    for e in range(episodes):
        state, _ = env.reset()
        log_probs = []
        rewards = []
        done = False
        while not done:
            state_t = torch.FloatTensor(state)
            probs = policy(state_t)
            m = Categorical(probs)
            action = m.sample()
            log_probs.append(m.log_prob(action))
            state, r, t, trc, _ = env.step(action.item())
            rewards.append(r)
            done = t or trc
        returns = compute_returns(rewards, gamma)
        loss = []
        for log_prob, Gt in zip(log_probs, returns):
            loss.append(-log_prob * Gt)
        optimizer.zero_grad()
        sum(loss).backward()
        optimizer.step()
        rewards_history.append(sum(rewards))
    return rewards_history

print('Exp 1: LR=0.01, Gamma=0.99')
r1 = train_reinforce(0.01, 0.99)
print('Exp 2: LR=0.001, Gamma=0.99')
r2 = train_reinforce(0.001, 0.99)

plt.figure()
plt.plot(r1, label='LR 0.01')
plt.plot(r2, label='LR 0.001')
plt.legend()
plt.savefig('../6/reinforce_comparison.png')
print('Done')