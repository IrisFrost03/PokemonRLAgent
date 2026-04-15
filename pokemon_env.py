import gym
from gym import spaces
import numpy as np
import random

class PokemonEnv(gym.Env):
    def seed(self, seed=None):
        np.random.seed(seed)
        random.seed(seed)
        return [seed]
    def __init__(self):
        super().__init__()
        # Observation: HP, opponent HP, player/opponent type, opponent name, PP x4, player status, opponent status
        self.observation_space = spaces.Box(low=0, high=1, shape=(11,), dtype=np.float32)

        # STATUS ENCODING: none=0, burn=1, poison=2, paralysis=3, sleep=4, confusion=5
        self.status_to_id = {None: 0, "burn": 1, "poison": 2, "paralysis": 3, "sleep": 4, "confusion": 5}

        # LIST OF POSSIBLE OPPONENTS
        self.pokemon_pool = [
            {
                "name": "Charizard",
                "type": "fire",
                "hp": 78,
                "moves": [
                    {"name": "Flamethrower", "power": 90, "accuracy": 1.0, "move_type": "fire", "pp":15, "effect": None},
                    {"name": "Solar Beam", "power": 120, "accuracy": 1.0, "move_type": "grass", "pp":10, "effect": None},
                    {"name": "Earthquake", "power": 100, "accuracy": 1.0, "move_type": "ground", "pp":10, "effect": None},
                    {"name": "Will-O-Wisp", "power": 0, "accuracy": 0.85, "move_type": "fire", "pp":15, "effect": "burn"},
                ]
            },
            {
                "name": "Jolteon",
                "type": "electric",
                "hp": 65,
                "moves": [
                    {"name": "Thunderbolt", "power": 90, "accuracy": 1.0, "move_type": "electric", "pp":15, "effect": None},
                    {"name": "Thunder", "power": 110, "accuracy": 0.7, "move_type": "electric", "pp":10, "effect": None},
                    {"name": "Shadow Ball", "power": 80, "accuracy": 1.0, "move_type": "ghost", "pp":15, "effect": None},
                    {"name": "Thunder Wave", "power": 0, "accuracy": 0.9, "move_type": "electric", "pp":20, "effect": "paralysis"},
                ]
            },
            {
                "name": "Venusaur",
                "type": "grass",
                "hp": 80,
                "moves": [
                    {"name": "Solar Beam", "power": 120, "accuracy": 1.0, "move_type": "grass", "pp":10, "effect": None},
                    {"name": "Sludge Bomb", "power": 90, "accuracy": 1.0, "move_type": "poison", "pp":10, "effect": None},
                    {"name": "Sleep Powder", "power": 0, "accuracy": 0.75, "move_type": "grass", "pp":15, "effect": "sleep"},
                    {"name": "Toxic", "power": 0, "accuracy": 0.9, "move_type": "poison", "pp":10, "effect": "poison"},
                ]
            },
            {
                "name": "Milotic",
                "type": "water",
                "hp": 80,
                "moves": [
                    {"name": "Scald", "power": 80, "accuracy": 1.0, "move_type": "water", "pp":15, "effect": None},
                    {"name": "Body Slam", "power": 85, "accuracy": 1.0, "move_type": "normal", "pp":15, "effect": None},
                    {"name": "Confuse Ray", "power": 0, "accuracy": 1.0, "move_type": "ghost", "pp":10, "effect": "confusion"},
                    {"name": "Ice Beam", "power": 90, "accuracy": 1.0, "move_type": "ice", "pp":10, "effect": None},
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

        # --- EXPLORATION (NEW) ---
        self.state_action_counts = {}   # tracks (state, action) visits
        self.intrinsic_beta = 0.01      # VERY IMPORTANT: keep small



    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.intrinsic_beta *= 0.995    # Doesn't explore as much over time
        self.done = False

        # RANDOM PLAYER
        player = self.pokemon_pool[np.random.randint(len(self.pokemon_pool))]

        # RANDOM OPPONENT (different)
        opponent = self.pokemon_pool[np.random.randint(len(self.pokemon_pool))]
        while opponent["name"] == player["name"]:
            opponent = self.pokemon_pool[np.random.randint(len(self.pokemon_pool))]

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

        # RESET STATUS EFFECTS
        self.player_status = None       # Current status condition
        self.player_status_turns = 0    # Turns remaining for status

        self.opponent_status = None
        self.opponent_status_turns = 0

        return self._get_obs()


    # Defining the status move number of turns
    def _apply_status(self, target, status, battle_log):
        # Only apply if target has no status already (one status at a time, like real Pokemon)
        if target == "opponent" and self.opponent_status is None:
            self.opponent_status = status
            if status == "sleep":
                self.opponent_status_turns = np.random.randint(2, 6)    # 2-5 turns
            elif status == "confusion":
                self.opponent_status_turns = np.random.randint(2, 6)    # 2-5 turns
            elif status == "paralysis":
                self.opponent_status_turns = np.random.randint(4, 11)   # 4-10 turns
            else:
                self.opponent_status_turns = 0  # burn/poison last until cured, no turn limit
            battle_log.append(f"{self.opponent_name} was inflicted with {status}!")
            return True

        elif target == "player" and self.player_status is None:
            self.player_status = status
            if status == "sleep":
                self.player_status_turns = np.random.randint(2, 6)
            elif status == "confusion":
                self.player_status_turns = np.random.randint(2, 6)
            elif status == "paralysis":
                self.player_status_turns = np.random.randint(4, 11)
            else:
                self.player_status_turns = 0
            battle_log.append(f"{self.player_name} was inflicted with {status}!")
            return True

        return False  # Status already exists, application failed


    # Actually gives out the statuses.
    def _process_status(self, target, battle_log):
        # Process status effects at the start of a turn
        # Returns True if the pokemon can move, False if it cannot
        if target == "player":
            status = self.player_status
            name = self.player_name
            max_hp = self.player_max_hp
        else:
            status = self.opponent_status
            name = self.opponent_name
            max_hp = self.opponent_max_hp

        can_move = True

        if status == "burn":
            # Burn: -1/8 max HP per turn
            burn_damage = max_hp / 8
            if target == "player":
                self.player_hp -= burn_damage
            else:
                self.opponent_hp -= burn_damage
            battle_log.append(f"{name} is hurt by its burn!")

        elif status == "poison":
            # Poison: -1/8 max HP per turn
            poison_damage = max_hp / 8
            if target == "player":
                self.player_hp -= poison_damage
            else:
                self.opponent_hp -= poison_damage
            battle_log.append(f"{name} is hurt by poison!")

        elif status == "paralysis":
            # Paralysis: 25% chance to be unable to move, lasts 4-10 turns
            if np.random.rand() < 0.25:
                can_move = False
                battle_log.append(f"{name} is paralyzed! It can't move!")
            self.player_status_turns -= 1 if target == "player" else 0
            self.opponent_status_turns -= 1 if target == "opponent" else 0
            # Check if paralysis wore off
            if target == "player" and self.player_status_turns <= 0:
                self.player_status = None
                battle_log.append(f"{name} is no longer paralyzed!")
            elif target == "opponent" and self.opponent_status_turns <= 0:
                self.opponent_status = None
                battle_log.append(f"{name} is no longer paralyzed!")

        elif status == "sleep":
            # Sleep: skips turns for 2-5 turns, then wakes up
            can_move = False
            battle_log.append(f"{name} is fast asleep!")
            if target == "player":
                self.player_status_turns -= 1
                if self.player_status_turns <= 0:
                    self.player_status = None
                    can_move = True  # Wakes up and can move on the turn it wakes
                    battle_log.append(f"{name} woke up!")
            else:
                self.opponent_status_turns -= 1
                if self.opponent_status_turns <= 0:
                    self.opponent_status = None
                    can_move = True
                    battle_log.append(f"{name} woke up!")

        elif status == "confusion":
            # Confusion: 50% chance to hurt itself, lasts 2-5 turns
            if target == "player":
                self.player_status_turns -= 1
                turns_left = self.player_status_turns
            else:
                self.opponent_status_turns -= 1
                turns_left = self.opponent_status_turns

            if turns_left <= 0:
                # Confusion wore off
                if target == "player":
                    self.player_status = None
                else:
                    self.opponent_status = None
                battle_log.append(f"{name} snapped out of confusion!")
            else:
                if np.random.rand() < 0.50:
                    # Hurt itself in confusion — fixed 40 power typeless damage
                    confusion_damage = 40 * 0.2
                    if target == "player":
                        self.player_hp -= confusion_damage
                    else:
                        self.opponent_hp -= confusion_damage
                    can_move = False
                    battle_log.append(f"{name} hurt itself in confusion!")

        return can_move


    def _get_obs(self):
        player_type_id = self.type_to_id[self.player_type]
        opponent_type_id = self.type_to_id[self.opponent_type]
        opponent_name_id = self.name_to_id[self.opponent_name]

        # Encode status as normalized float
        player_status_id = self.status_to_id[self.player_status]
        opponent_status_id = self.status_to_id[self.opponent_status]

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

            player_status_id / len(self.status_to_id),     # Player status (normalized)
            opponent_status_id / len(self.status_to_id),   # Opponent status (normalized)
        ], dtype=np.float32)

        return np.clip(obs, 0, 1)


    def step(self, action):
        if self.done:
            return self._get_obs(), 0, self.done, {}

        reward = 0
        battle_log = []  # Collect all messages for this turn in order

        # Player attack-----------------------------------------------------------------------
        valid_moves = [i for i in range(len(self.current_pp)) if self.current_pp[i] > 0]

        # Process player status before acting (paralysis/sleep/confusion may skip turn)
        player_can_move = self._process_status("player", battle_log)

        # If no moves left → STRUGGLE
        if len(valid_moves) == 0:
            move_name = "Struggle"
            damage = 0.5 * 0.2
            player_hit = True

            # recoil damage
            self.player_hp -= 0.1
            battle_log.append(f"{self.player_name} used Struggle! It hurt itself!")

        elif not player_can_move:
            # Player is paralyzed/asleep/confused and can't move this turn
            move_name = "None"
            damage = 0
            player_hit = False

        else:
            # Force valid move if agent picks empty PP
            if self.current_pp[action] <= 0:
                action = np.random.choice(valid_moves)

            move = self.move_data[action]
            move_name = move["name"]
            move_type = move["move_type"]
            move_effect = move.get("effect", None)

            effectiveness = self.type_chart.get(move_type, {}).get(self.opponent_type, 1.0)

            # Use PP
            self.current_pp[action] -= 1

            # STATUS MOVE: power=0 means its a status move, apply effect instead of damage
            if move["power"] == 0:
                damage = 0
                player_hit = False
                if np.random.rand() < move["accuracy"]:
                    player_hit = True
                    battle_log.append(f"{self.player_name} used {move_name}!")
                    if move_effect:
                        applied = self._apply_status("opponent", move_effect, battle_log)
                        if applied:
                            reward += 1.0  # Reward for successfully inflicting status
                else:
                    battle_log.append(f"{self.player_name}'s {move_name} missed!")

            else:
                # DAMAGE MOVE: allow for missing
                if np.random.rand() < move["accuracy"]:
                    # Burn halves attack damage
                    burn_multiplier = 0.5 if self.player_status == "burn" else 1.0
                    damage = move["power"] * 0.2 * effectiveness * burn_multiplier
                    player_hit = True

                    battle_log.append(f"{self.player_name} used {move_name}!")
                    if effectiveness == 0:
                        battle_log.append(f"{move_name} has no effect!")
                    elif effectiveness > 1.0:
                        battle_log.append(f"{move_name} was super effective!")
                    elif effectiveness < 1.0:
                        battle_log.append(f"{move_name} is not very effective...")

                else:
                    damage = 0
                    player_hit = False
                    battle_log.append(f"{self.player_name} used {move_name}!")
                    battle_log.append(f"{self.player_name}'s attack missed!")

        self.opponent_hp -= damage

        # Opponent attacks -----------------------------------------------------------------------------------
        valid_opp_moves = [i for i in range(len(self.opponent_pp)) if self.opponent_pp[i] > 0]

        # Process opponent status before acting
        opponent_can_move = self._process_status("opponent", battle_log)

        if len(valid_opp_moves) == 0:
            opp_move_name = "Struggle"
            opp_damage = 0.5 * 0.2
            opponent_hit = True

            self.opponent_hp -= 0.1
            battle_log.append(f"{self.opponent_name} used Struggle! It hurt itself!")

        elif not opponent_can_move:
            # Opponent is paralyzed/asleep/confused and can't move this turn
            opp_move_name = "None"
            opp_damage = 0
            opponent_hit = False

        else:
            opp_action = np.random.randint(0, 4)

            if self.opponent_pp[opp_action] <= 0:
                opp_action = np.random.choice(valid_opp_moves)

            opponent_move = self.opponent_move_data[opp_action]
            opp_move_name = opponent_move["name"]
            opp_move_type = opponent_move["move_type"]
            opp_move_effect = opponent_move.get("effect", None)

            opp_effectiveness = self.type_chart.get(opp_move_type, {}).get(self.player_type, 1.0)

            self.opponent_pp[opp_action] -= 1

            # STATUS MOVE: opponent uses status move
            if opponent_move["power"] == 0:
                opp_damage = 0
                opponent_hit = False
                if np.random.rand() < opponent_move["accuracy"]:
                    opponent_hit = True
                    battle_log.append(f"{self.opponent_name} used {opp_move_name}!")  # Move name FIRST
                    if opp_move_effect:
                        self._apply_status("player", opp_move_effect, battle_log)
                else:
                    battle_log.append(f"{self.opponent_name}'s {opp_move_name} missed!")

            else:
                # Check if opponent hits
                if np.random.rand() < opponent_move["accuracy"]:
                    # Burn halves attack damage
                    opp_burn_multiplier = 0.5 if self.opponent_status == "burn" else 1.0
                    opp_damage = opponent_move["power"] * 0.2 * opp_effectiveness * opp_burn_multiplier
                    opponent_hit = True

                    battle_log.append(f"{self.opponent_name} used {opp_move_name}!")
                    if opp_effectiveness == 0:
                        battle_log.append(f"{opp_move_name} has no effect!")
                    elif opp_effectiveness > 1.0:
                        battle_log.append(f"{opp_move_name} was super effective!")
                    elif opp_effectiveness < 1.0:
                        battle_log.append(f"{opp_move_name} is not very effective...")

                else:
                    opp_damage = 0
                    opponent_hit = False
                    battle_log.append(f"{self.opponent_name} used {opp_move_name}!")
                    battle_log.append(f"{self.opponent_name}'s attack missed!")

        self.player_hp -= opp_damage

        self.player_hp = max(self.player_hp, 0)
        self.opponent_hp = max(self.opponent_hp, 0)


        # Rewarding -----------------------------------------------------------------------------------------
        
        
        # Base Reward: damage dealt minus damage taken (normalized by max HP)
        reward += 0.1 * ((damage / self.opponent_max_hp) - (opp_damage / self.player_max_hp))

        # --- INTRINSIC REWARD (NOVELTY) --------------------
        state_key = self._get_state_key()
        state_action_key = (state_key, int(action))

        # Update count
        if state_action_key not in self.state_action_counts:
            self.state_action_counts[state_action_key] = 0

        self.state_action_counts[state_action_key] += 1

        # Compute novelty bonus
        intrinsic_reward = 1.0 / np.sqrt(self.state_action_counts[state_action_key])

        # Add to total reward (scaled!)
        reward += self.intrinsic_beta * intrinsic_reward

        # Encourage move variety / punish repetition
        if self.last_action is not None:
            if action == self.last_action:
                self.repeat_count += 1
                reward -= 2 * self.repeat_count  # increasing penalty
            else:
                reward += 5  # small reward for switching moves
                self.repeat_count = 0

        self.last_action = action

        # Encourage type advantage
        if 'effectiveness' in locals():
            if effectiveness > 1.0:
                reward += 0.3
            elif effectiveness < 1.0:
                reward -= 0.2

        # Reward for opponent being statused (passive pressure)
        if self.opponent_status is not None:
            reward += 0.2

        # Win / Lose
        if self.player_hp <= 0:
            reward -= 25
            self.done = True
        elif self.opponent_hp <= 0:
            reward += 25
            self.done = True

        # Info dictionary with move names and hit info
        info = {
            "player_move": move_name,
            "opponent_move": opp_move_name,
            "player_hit": player_hit,
            "opponent_hit": opponent_hit,
            "player_status": self.player_status,       # Added status to info for test_agent display
            "opponent_status": self.opponent_status,
            "battle_log": battle_log                   # All messages for this turn in order
        }

        obs = self._get_obs()

        if np.any(np.isnan(obs)):
            print("WARNING: NaN detected in observation")
            obs = np.nan_to_num(obs)

        return obs, reward, self.done, info
    
    def _get_state_key(self):
        def hp_bucket(hp, max_hp):
            ratio = float(hp) / float(max_hp)
            if ratio < 0.33:
                return 0
            elif ratio < 0.66:
                return 1
            else:
                return 2

        return (
            str(self.player_type),
            str(self.opponent_type),
            int(hp_bucket(self.player_hp, self.player_max_hp)),
            int(hp_bucket(self.opponent_hp, self.opponent_max_hp)),
            str(self.player_status),
            str(self.opponent_status)
        )
    

    
    
