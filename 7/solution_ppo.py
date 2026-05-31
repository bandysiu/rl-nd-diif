import gymnasium as gym
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import numpy as np

def run_ppo(lr, name):
    env = gym.make('CartPole-v1')
    model = PPO('MlpPolicy', env, learning_rate=lr, verbose=0)
    rewards = []
    for i in range(10):
        model.learn(total_timesteps=1000, reset_num_timesteps=False)
        mean_r, _ = evaluate_policy(model, env, n_eval_episodes=5)
        rewards.append(mean_r)
    env.close()
    return rewards

print('Exp 1: LR=0.0003')
r1 = run_ppo(0.0003, 'Standard')
print('Exp 2: LR=0.01')
r2 = run_ppo(0.01, 'Aggressive')

plt.figure()
plt.plot(np.arange(1, 11)*1000, r1, label='LR 0.0003')
plt.plot(np.arange(1, 11)*1000, r2, label='LR 0.01')
plt.xlabel('Timesteps')
plt.ylabel('Mean Reward')
plt.title('PPO Hyperparameter Comparison')
plt.legend()
plt.grid()
plt.savefig('../7/ppo_comparison.png')
print('Done')