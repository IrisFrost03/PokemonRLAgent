import numpy as np
from pokemon_env import PokemonEnv
from dqn_agent import DQNAgent

EPISODES = 50

def main():
    env = PokemonEnv()

    agent = DQNAgent()
    agent.load("league/dqn_final.pt")
    agent.epsilon = 0.0  # IMPORTANT: no randomness

    wins = 0

    for ep in range(EPISODES):
        obs = env.reset()
        done = False

        while not done:
            action = agent.select_action(obs, greedy=True)
            obs, reward, done, info = env.step(action)

        if env.player_hp > 0 and env.opponent_hp <= 0:
            wins += 1

        print(f"Episode {ep+1}: {info['player_move']} vs {info['opponent_move']}")

    print("\n=== FINAL RESULTS ===")
    print(f"Win rate: {wins}/{EPISODES} = {wins/EPISODES:.2f}")

if __name__ == "__main__":
    main()