import gym
from gym import spaces
import numpy as np

class PokemonEnv(gym.Env):
    def __init__(self, verbose=True):
        super().__init__()
        # Observation: your HP, opponent HP, 4 move powers
        self.observation_space = spaces.Box(low=0, high=1, shape=(9,), dtype=np.float32)  # FIXED: was (6,)


        # LIST OF POSSIBLE OPPONENTS
        self.pokemon_pool = [
            {
                "name": "Charizard",
                "type": "fire",
                "hp": 78,
                "moves": [
                    {"name": "Flamethrower", "power": 90, "accuracy": 1.0, "move_type": "fire", "pp":15},
                    {"name": "Solar Beam", "power": 120, "accuracy": 1.0, "move_type": "grass", "pp":10},
                    {"name": "Earthquake", "power": 100, "accuracy": 1.0, "move_type": "ground", "pp":10},
                    {"name": "Dragon Claw", "power": 80, "accuracy": 1.0, "move_type": "dragon", "pp":15},
                ]
            },
            {
                "name": "Jolteon",
                "type": "electric",
                "hp": 65,
                "moves": [
                    {"name": "Thunderbolt", "power": 90, "accuracy": 1.0, "move_type": "electric", "pp":15},
                    {"name": "Thunder", "power": 110, "accuracy": 0.7, "move_type": "electric", "pp":10},
                    {"name": "Shadow Ball", "power": 80, "accuracy": 1.0, "move_type": "ghost", "pp":15},
                    {"name": "Double Kick", "power": 60, "accuracy": 1.0, "move_type": "fighting", "pp":30},
                ]
            },
            {
                "name": "Venusaur",
                "type": "grass",
                "hp": 80,
                "moves": [
                    {"name": "Solar Beam", "power": 120, "accuracy": 1.0, "move_type": "grass", "pp":10},
                    {"name": "Sludge Bomb", "power": 90, "accuracy": 1.0, "move_type": "poison", "pp":10},
                    {"name": "Earthquake", "power": 100, "accuracy": 1.0, "move_type": "ground", "pp":10},
                    {"name": "Tackle", "power": 40, "accuracy": 1.0, "move_type": "normal", "pp":35},
                ]
            },
            {
                "name": "Milotic",
                "type": "water",
                "hp": 80,
                "moves": [
                    {"name": "Scald", "power": 80, "accuracy": 1.0, "move_type": "water", "pp":15},
                    {"name": "Body Slam", "power": 85, "accuracy": 1.0, "move_type": "normal", "pp":15},
                    {"name": "Skitter Smack", "power": 70, "accuracy": 90, "move_type": "poison", "pp":10},
                    {"name": "Ice Beam", "power": 90, "accuracy": 1.0, "move_type": "ice", "pp":10},
                ]
            }
        ]


        all_types_set = set()

        for p in self.pokemon_pool:
            all_types_set.add(p["type"])
            for m in p["moves"]:
                all_types_set.add(m["move_type"])

        self.all_types = sorted(list(all_types_set))
        self.type_to_id = {t: i for i, t in enumerate(self.all_types)}

        # NAME ENCODING
        self.all_names = [p["name"] for p in self.pokemon_pool]
        self.name_to_id = {n: i for i, n in enumerate(self.all_names)}


        
        self.type_chart = { #Type chart dictionary (attacker left, defender right)
            "normal": {"rock": 0.5,"ghost": 0.0,"steel": 0.5},
            "fire": {"fire": 0.5, "water": 0.5,"grass": 2.0,"ice": 2.0,"bug": 2.0,"rock": 0.5,"dragon": 0.5,"steel": 2.0},
            "water": {"fire": 2.0, "water": 0.5, "grass": 0.5, "ground": 2.0, "rock": 2.0, "dragon": 0.5},
            "electric": {"water": 2.0, "electric": 0.5, "grass": 0.5, "ground": 0.0, "flying": 2.0, "dragon": 0.5},
            "grass": {"water": 2.0, "ground": 2.0, "rock": 2.0, "fire": 0.5, "grass": 0.5, "poison": 0.5, "flying": 0.5, "bug": 0.5, "dragon": 0.5, "steel": 0.5},
            "ice":{"grass": 2.0, "ground": 2.0, "flying": 2.0, "dragon": 2.0, "fire": 0.5, "water": 0.5, "ice": 0.5, "steel": 0.5},
            "fighting":{"normal": 2.0, "ice": 2.0, "rock": 2.0, "dark": 2.0, "steel": 2.0, "poison": 0.5, "flying": 0.5, "psychic": 0.5, "bug": 0.5, "fairy": 0.5, "ghost": 0.0},
            "poison":{"grass": 2.0, "fairy": 2.0, "poison": 0.5, "ground": 0.5, "rock": 0.5, "ghost": 0.5, "steel": 0.0},
            "flying":{"fire": 2.0, "electric": 2.0, "poison": 2.0, "rock": 2.0, "steel": 2.0, "grass": 0.5, "bug": 0.5, "flying": 0.0},
            "psychic":{"fighting": 2.0, "poison": 2.0, "psychic": 0.5, "steel": 0.5, "dark": 0.0},
            "bug":{"grass": 2.0, "psychic": 2.0, "dark": 2.0, "fire": 0.5, "fighting": 0.5, "poison": 0.5, "flying": 0.5, "ghost": 0.5, "steel": 0.5, "fairy": 0.5},
            "rock":{"fire": 2.0, "ice": 2.0, "flying": 2.0, "bug": 2.0, "fighting": 0.5, "ground": 0.5, "steel": 0.5},
            "ghost":{"psychic": 2.0, "ghost": 2.0, "dark": 0.5, "normal": 0.0},
            "dragon":{"dragon": 2.0, "steel": 0.5, "fairy": 0.0},
            "dark":{"psychic": 2.0, "ghost": 2.0, "fighting": 0.5, "dark": 0.5, "fairy": 0.5},
            "steel":{"ice": 2.0, "rock": 2.0, "fairy": 2.0, "fire": 0.5, "water": 0.5, "electric": 0.5, "steel": 0.5},
            "fairy":{"fighting": 2.0, "dragon": 2.0, "dark": 2.0, "fire": 0.5, "poison": 0.5, "steel": 0.5},
        }

        

        # Action: choose move 0-3
        self.action_space = spaces.Discrete(4)

        # Verbose flag to control printing (so training doesn't spam)
        self.verbose = verbose

        self.reset()

    
    def reset(self):
        self.done = False

        # RANDOM PLAYER
        player = np.random.choice(self.pokemon_pool)

        # RANDOM OPPONENT (different)
        opponent = np.random.choice(self.pokemon_pool)
        while opponent["name"] == player["name"]:
            opponent = np.random.choice(self.pokemon_pool)

        # PLAYER SETUP
        self.player_name = player["name"]
        self.player_type = player["type"]
        self.move_data = player["moves"]
        self.player_max_hp = player["hp"]
        self.player_hp = self.player_max_hp

        # OPPONENT SETUP
        self.opponent_name = opponent["name"]
        self.opponent_type = opponent["type"]
        self.opponent_move_data = opponent["moves"]
        self.opponent_max_hp = opponent["hp"]
        self.opponent_hp = self.opponent_max_hp

        # RESET PP
        self.current_pp = [move["pp"] for move in self.move_data]
        self.opponent_pp = [move["pp"] for move in self.opponent_move_data]

        # RESET TRACKING
        self.last_action = None
        self.repeat_count = 0

        return self._get_obs()



    def _get_obs(self):
        player_type_id = self.type_to_id[self.player_type]
        opponent_type_id = self.type_to_id[self.opponent_type]
        opponent_name_id = self.name_to_id[self.opponent_name]

        obs = np.array([
            self.player_hp / self.player_max_hp,
            self.opponent_hp / self.opponent_max_hp,

            player_type_id / len(self.type_to_id),
            opponent_type_id / len(self.type_to_id),

            opponent_name_id / len(self.name_to_id),

            self.current_pp[0] / self.move_data[0]["pp"],
            self.current_pp[1] / self.move_data[1]["pp"],
            self.current_pp[2] / self.move_data[2]["pp"],
            self.current_pp[3] / self.move_data[3]["pp"],
        ], dtype=np.float32)

        return np.clip(obs, 0, 1)




    def step(self, action):
        if self.done:
            return self._get_obs(), 0, self.done, {}

        # Player attack-----------------------------------------------------------------------
        valid_moves = [i for i in range(len(self.current_pp)) if self.current_pp[i] > 0]

        # If no moves left → STRUGGLE
        if len(valid_moves) == 0:
            move_name = "Struggle"
            damage = 0.5 * 0.2
            player_hit = True

            # recoil damage
            self.player_hp -= 0.1

            if self.verbose:
                print(f"{self.player_name} used Struggle! It hurt itself!")

        else:
            # Force valid move if agent picks empty PP
            if self.current_pp[action] <= 0:
                action = np.random.choice(valid_moves)

            move = self.move_data[action]
            move_name = move["name"]
            move_type = move["move_type"]

            effectiveness = self.type_chart.get(move_type, {}).get(self.opponent_type, 1.0)

            # Use PP
            self.current_pp[action] -= 1

            # allows for missing
            if np.random.rand() < move["accuracy"]:
                damage = move["power"] * 0.2 * effectiveness
                player_hit = True

                if self.verbose:
                    if effectiveness == 0:
                        print(f"{move_name} has no effect!")
                    elif effectiveness > 1.0:
                        print(f"{move_name} was super effective!")
                    elif effectiveness < 1.0:
                        print(f"{move_name} is not very effective...")

            else:
                damage = 0
                player_hit = False
                if self.verbose:
                    print(f"{self.player_name}'s attack missed!")

        self.opponent_hp -= damage

        # Opponent attacks -----------------------------------------------------------------------------------
        valid_opp_moves = [i for i in range(len(self.opponent_pp)) if self.opponent_pp[i] > 0]

        if len(valid_opp_moves) == 0:
            opp_move_name = "Struggle"
            opp_damage = 0.5 * 0.2
            opponent_hit = True

            self.opponent_hp -= 0.1

            if self.verbose:
                print(f"{self.opponent_name} used Struggle! It hurt itself!")

        else:
            opp_action = np.random.randint(0, 4)

            if self.opponent_pp[opp_action] <= 0:
                opp_action = np.random.choice(valid_opp_moves)

            opponent_move = self.opponent_move_data[opp_action]
            opp_move_name = opponent_move["name"]
            opp_move_type = opponent_move["move_type"]

            opp_effectiveness = self.type_chart.get(opp_move_type, {}).get(self.player_type, 1.0)

            self.opponent_pp[opp_action] -= 1

            # Check if opponent hits
            if np.random.rand() < opponent_move["accuracy"]:
                opp_damage = opponent_move["power"] * 0.2 * opp_effectiveness
                opponent_hit = True

                if self.verbose:
                    if opp_effectiveness == 0:
                        print(f"{opp_move_name} has no effect!")
                    elif opp_effectiveness > 1.0:
                        print(f"{opp_move_name} was super effective!")
                    elif opp_effectiveness < 1.0:
                        print(f"{opp_move_name} is not very effective...")

            else:
                opp_damage = 0
                opponent_hit = False
                if self.verbose:
                    print(f"{self.opponent_name}'s attack missed!")

        self.player_hp -= opp_damage

        self.player_hp = max(self.player_hp, 0)
        self.opponent_hp = max(self.opponent_hp, 0)



        # Rewarding -----------------------------------------------------------------------------------------
        # Base Reward
        reward = damage - opp_damage

        # Encourage move variety / punish repetition 
        if self.last_action is not None:
            if action == self.last_action:
                self.repeat_count += 1
                reward -= 10 * self.repeat_count  # increasing penalty
            else:
                reward += 15  # small reward for switching moves
                self.repeat_count = 0

        self.last_action = action


        # Encourage type advantage
        if 'effectiveness' in locals():
            if effectiveness > 1.0:
                reward += 0.5
            elif effectiveness < 1.0:
                reward -= 0.2

        # Win / Lose
        if self.player_hp <= 0:
            reward -= 3
            self.done = True
        elif self.opponent_hp <= 0:
            reward += 3
            self.done = True

        # Info dictionary with move names and hit info
        info = {
            "player_move": move_name,
            "opponent_move": opp_move_name,
            "player_hit": player_hit,
            "opponent_hit": opponent_hit
        }

        obs = self._get_obs()

        if np.any(np.isnan(obs)):
            print("WARNING: NaN detected in observation")
            obs = np.nan_to_num(obs)

        return obs, reward, self.done, info