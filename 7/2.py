Šiame kode analizuojama, kaip skirtingos learning rate reikšmės veikia PPO algoritmo mokymąsi. Modelis kelis kartus apmokomas naudojant skirtingus parametrus, apskaičiuojamas vidutinis reward ir nubraižomas rezultatų grafikas. Tikslas – palyginti, kuri learning rate reikšmė leidžia agentui mokytis efektyviausiai.This code analyzes how different learning rate values affect PPO algorithm training. The model is trained multiple times using different parameters, the mean reward is calculated, and a results graph is plotted. The goal is to compare which learning rate value allows the agent to learn most effectively.

learning_rates = [0.0001, 0.0003, 0.001]
results = []

for lr in learning_rates:
    env = gym.make("CartPole-v1")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=lr,
        gamma=0.99,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        clip_range=0.2,
        verbose=0
    )

    model.learn(total_timesteps=10000)

    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
    results.append(mean_reward)

    print(f"Learning rate: {lr}, Mean reward: {mean_reward}")

    env.close()

plt.plot(learning_rates, results, marker="o")
plt.xlabel("Learning rate")
plt.ylabel("Mean reward")
plt.title("PPO: learning rate įtaka rezultatui/affect to the result")
plt.grid()
plt.show()