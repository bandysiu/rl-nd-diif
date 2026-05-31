!pip install gymnasium -q

import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

env = gym.make("CartPole-v1")

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

print("State size:", state_size)
print("Action size:", action_size)

# Install Dueling DQN Network model

class DuelingDQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DuelingDQN, self).__init__()

        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)

        # Value stream
        self.value = nn.Linear(128, 1)

        # Advantage stream
        self.advantage = nn.Linear(128, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        value = self.value(x)
        advantage = self.advantage(x)

        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.FloatTensor(states),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_states),
            torch.FloatTensor(dones)
        )

    def __len__(self):
        return len(self.buffer)

# Hyperparameters that we can change :)

episodes = 500 #try some more
batch_size = 64
gamma = 0.99
learning_rate = 0.005 #try some more

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995

target_update = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Our lab odels

policy_net = DuelingDQN(state_size, action_size).to(device)
target_net = DuelingDQN(state_size, action_size).to(device)

target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
memory = ReplayBuffer()

# Select actions

def select_action(state, epsilon):
    if random.random() < epsilon:
        return env.action_space.sample()
    else:
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = policy_net(state)
        return q_values.argmax().item()

# Training function: Double DQN update

def train_step():
    if len(memory) < batch_size:
        return

    states, actions, rewards, next_states, dones = memory.sample(batch_size)

    states = states.to(device)
    actions = actions.to(device)
    rewards = rewards.to(device)
    next_states = next_states.to(device)
    dones = dones.to(device)

    # Current Q-values
    current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    # Double DQN:
    # Most important part -> Policy network -> chooses the best action
    next_actions = policy_net(next_states).argmax(1)

    # Target network -> evaluates that action
    next_q = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)

    target_q = rewards + gamma * next_q * (1 - dones)

    loss = F.mse_loss(current_q, target_q.detach())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Training loop or training circle

rewards_history = []

for episode in range(episodes):
    state, info = env.reset()
    total_reward = 0

    done = False

    while not done:
        action = select_action(state, epsilon)

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        memory.add(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

        train_step()

    rewards_history.append(total_reward)

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    if episode % target_update == 0:
        target_net.load_state_dict(policy_net.state_dict())

    if (episode + 1) % 20 == 0:
        print(f"Episode {episode+1}/{episodes}, Reward: {total_reward}, Epsilon: {epsilon:.3f}")

# Plot rewards

plt.figure(figsize=(10, 5))
plt.plot(rewards_history)
plt.xlabel("Episode") #you can translate it to LT
plt.ylabel("Reward") #you can translate it to LT
plt.title("Dueling Double DQN Training Results") #you can translate it to LT
plt.grid()
plt.show()

# Test trained agent

test_env = gym.make("CartPole-v1", render_mode="rgb_array")

state, info = test_env.reset()
done = False
total_reward = 0

frames = []

while not done:
    frame = test_env.render()
    frames.append(frame)

    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

    with torch.no_grad():
        action = policy_net(state_tensor).argmax().item()

    next_state, reward, terminated, truncated, info = test_env.step(action)

    done = terminated or truncated
    state = next_state
    total_reward += reward

test_env.close()

print("Test reward:", total_reward)

# Animation part

import matplotlib.animation as animation
from IPython.display import HTML

fig = plt.figure(figsize=(6, 4))
plt.axis("off")

im = plt.imshow(frames[0])

def animate(i):
    im.set_array(frames[i])
    return [im]

ani = animation.FuncAnimation(
    fig,
    animate,
    frames=len(frames),
    interval=40,
    blit=True
)

HTML(ani.to_jshtml())
