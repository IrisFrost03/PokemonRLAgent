import gym
from gym import spaces
import numpy as np

class PokemonEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # Observation: player HP, opponent HP, 4 move powers
        self.observation_space = spaces.Box(low=0, high=1, shape=(6,), dtype=np.float32)
        # Action: choose move 0-3
        self.action_space = spaces.Discrete(4)
        self.reset()

    def reset(self):
        self.player_hp = 1.0
        self.opponent_hp = 1.0
        self.done = False
        return self._get_obs()

    def _get_obs(self):
        # [player_hp, opponent_hp, move1, move2, move3, move4]
        return np.array([self.player_hp, self.opponent_hp, 0.5, 0.7, 0.3, 0.9], dtype=np.float32)

    def step(self, action):
        if self.done:
            return self._get_obs(), 0, self.done, {}
        # Player attack
        move_power = [0.5, 0.7, 0.3, 0.9][action]
        damage = move_power * 0.2
        self.opponent_hp -= damage
        # Opponent attacks randomly
        opp_damage = np.random.rand() * 0.2
        self.player_hp -= opp_damage
        # Reward calculation
        reward = damage - opp_damage
        # Check if battle ended
        if self.player_hp <= 0:
            reward -= 10
            self.done = True
        elif self.opponent_hp <= 0:
            reward += 10
            self.done = True
        return self._get_obs(), reward, self.done, {}
