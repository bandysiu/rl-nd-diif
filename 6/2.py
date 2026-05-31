Šiame laboratoriniame darbe analizuosite, kaip skirtingi hyperparametrai veikia Policy Gradient algoritmo mokymąsi naudojant CartPole-v1 aplinką. Keisite learning rate, discount factor (γ) ir batch size reikšmes bei stebėsite reward pokyčius, mokymosi greitį ir algoritmo stabilumą. Laboratorinio darbo pabaigoje palyginsite, kurie hyperparametrai leidžia agentui mokytis efektyviausiai.In this laboratory work, you will analyze how different hyperparameters affect the learning process of the Policy Gradient algorithm using the CartPole-v1 environment. You will modify the learning rate, discount factor (γ), and batch size values while observing reward changes, learning speed, and training stability. At the end of the laboratory work, you will compare which hyperparameter settings allow the agent to learn most effectively.

!pip install gymnasium[classic-control] stable-baselines3 sb3-contrib -q
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Here we change parameters
ENV_NAME = "CartPole-v1"
LEARNING_RATE = 0.01     # try-> 0.1, 0.01, 0.001
GAMMA = 0.99             # try-> 0.90, 0.95, 0.99
EPISODES = 300           # change upon Your wish
HIDDEN_SIZE = 128        # try: 64, 128, 256

env = gym.make(ENV_NAME)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.model(x)


policy = PolicyNetwork()
optimizer = optim.Adam(policy.parameters(), lr=LEARNING_RATE)


def compute_returns(rewards, gamma):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)

    returns = torch.tensor(returns, dtype=torch.float32)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    return returns


episode_rewards = []

for episode in range(EPISODES):
    state, _ = env.reset()
    log_probs = []
    rewards = []

    done = False

    while not done:
        state_tensor = torch.tensor(state, dtype=torch.float32)
        probs = policy(state_tensor)

        distribution = torch.distributions.Categorical(probs)
        action = distribution.sample()

        next_state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        log_probs.append(distribution.log_prob(action))
        rewards.append(reward)

        state = next_state

    returns = compute_returns(rewards, GAMMA)

    loss = []
    for log_prob, G in zip(log_probs, returns):
        loss.append(-log_prob * G)

    loss = torch.stack(loss).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    total_reward = sum(rewards)
    episode_rewards.append(total_reward)

    if episode % 20 == 0:
        print(f"Episode {episode}, Reward: {total_reward}")

env.close()

plt.plot(episode_rewards)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title(f"Policy Gradient | LR={LEARNING_RATE}, Gamma={GAMMA}, Hidden={HIDDEN_SIZE}")
plt.grid()
plt.show()