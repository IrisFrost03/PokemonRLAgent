from stable_baselines3 import PPO
from pokemon_env import PokemonEnv

# Step 1: Create the environment
env = PokemonEnv()

# Step 2: Create the RL agent using PPO
model = PPO("MlpPolicy", env, verbose=1, device="cpu")

# Step 3: Train the agent
print("Training started...")
model.learn(total_timesteps=300000)  # I DID increase this later

# Step 4: Save the trained agent
model.save("pokemon_agent")
print("Training complete! Model saved as 'pokemon_agent'.")
