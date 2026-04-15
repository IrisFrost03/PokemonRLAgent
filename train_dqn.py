import numpy as np
from pokemon_env import PokemonEnv
from dqn_agent import DQNAgent

EPISODES = 1000
MAX_STEPS = 200

env = PokemonEnv()
agent = DQNAgent()

all_rewards = []

for episode in range(EPISODES):
    obs = env.reset()
    done = False
    total_reward = 0

    for step in range(MAX_STEPS):
        action = agent.select_action(obs)
        next_obs, reward, done, info = env.step(action)

        agent.store(obs, action, reward, next_obs, float(done))
        agent.train_step()

        obs = next_obs
        total_reward += reward

        if done:
            break

    all_rewards.append(total_reward)

    if (episode + 1) % 20 == 0:
        avg_reward = np.mean(all_rewards[-20:])
        print(f"Episode {episode+1} | Avg Reward (last 20): {avg_reward:.2f} | Epsilon: {agent.epsilon:.3f}")

print("Training complete!")

# Save model
agent.save("dqn_test.pt")