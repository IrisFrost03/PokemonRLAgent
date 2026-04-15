from stable_baselines3 import PPO
from pokemon_env import PokemonEnv
import time

#load environment and trained model
env = PokemonEnv()
model = PPO.load("pokemon_agent")

episodes = 3
for ep in range(episodes):
    obs = env.reset()
    done = False
    total_reward = 0
    turn = 1
    print(f"\n=== Episode {ep+1}: {env.player_name} vs {env.opponent_name} ===")
    while not done:
        action, _states = model.predict(obs)
        obs, reward, done, info = env.step(action)
        total_reward += reward

        print(f"\nTurn {turn}:")
        for message in info["battle_log"]:
            print(message)

        #ADDED A PRETTY HP BAR :3
        def hp_bar(hp):
            bars = int(hp * 20)
            return "[" + "#" * bars + "-" * (20 - bars) + "]"
        if not done:  # Only print HP bar if battle is still going
            print(f"{env.player_name}: {hp_bar(obs[0])} {obs[0]:.2f}")
            print(f"{env.opponent_name}: {hp_bar(obs[1])} {obs[1]:.2f}")

        turn += 1
        time.sleep(0.2) #Lowered the pause timing for training/testing purposes

    
    if env.player_hp > 0:
        print(f"{env.player_name} wins!")
    else:
        print(f"{env.opponent_name} wins!")
    print(f"Total Reward: {total_reward:.2f}")