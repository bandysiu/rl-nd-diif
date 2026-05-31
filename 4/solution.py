import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

def train(env, n, ed):
 q = np.zeros((500, 6))
 rh = []
 e = 1.0
 for _ in range(n):
  s, _ = env.reset()
  d = False
  tr = 0
  a = np.random.choice(6) if np.random.rand() < e else np.argmax(q[s])
  while not d:
   ns, r, t, trc, _ = env.step(a)
   d = t or trc
   na = np.random.choice(6) if np.random.rand() < e else np.argmax(q[ns])
   q[s, a] += 0.1 * (r + 0.9 * q[ns, na] - q[s, a])
   s, a, tr = ns, na, tr + r
  rh.append(tr)
  e = max(0.01, e * ed)
 return rh

env = gym.make('Taxi-v3')
r1 = train(env, 1000, 0.4)
r2 = train(env, 1000, 0.99)
plt.plot(r1)
plt.plot(r2)
plt.savefig('plot.png')
print('Done')