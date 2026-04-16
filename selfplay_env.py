import numpy as np
import torch
import os
import random
from pokemon_env import PokemonEnv


# ── League Manager ────────────────────────────────────────────────────────────

class LeagueManager:
    """
    Keeps a pool of saved agent snapshots (both PPO and DQN).
    At the start of each episode, SelfPlayEnv asks the league for an opponent
    policy to use. This forces the learning agent to face a diverse range of
    past strategies rather than one fixed opponent.

    Snapshot format saved to disk:
        league/dqn_step_1000.pt   ← DQN checkpoint
        league/ppo_step_1000.zip  ← PPO checkpoint (stable-baselines3 format)
    """

    def __init__(self, league_dir="league", initial_random_prob=0.2):
        """
        league_dir         : folder where snapshots are saved
        initial_random_prob: chance of picking a purely random opponent
                             instead of a league member (keeps early variety)
        """
        self.league_dir = league_dir
        self.initial_random_prob = initial_random_prob
        self.snapshots = []     # list of {"type": "dqn"|"ppo", "path": str, "step": int}
        os.makedirs(league_dir, exist_ok=True)

    def add_snapshot(self, agent_type, path, step):
        """Register a newly saved snapshot into the league pool."""
        entry = {"type": agent_type, "path": path, "step": step}
        self.snapshots.append(entry)
        print(f"[League] Added {agent_type} snapshot at step {step} → {path}")

    def sample_opponent(self):
        """
        Returns a callable policy function  f(obs) → action  or None.
        None means 'use random moves' (opponent acts randomly this episode).
        """
        # Always random if pool is empty, or with probability initial_random_prob
        if not self.snapshots or random.random() < self.initial_random_prob:
            return None

        snapshot = random.choice(self.snapshots)

        if snapshot["type"] == "dqn":
            return self._load_dqn_policy(snapshot["path"])
        elif snapshot["type"] == "ppo":
            return self._load_ppo_policy(snapshot["path"])

        return None

    def _load_dqn_policy(self, path):
        """Load a DQN checkpoint and return a greedy policy function."""
        from dqn_agent import DQNNetwork
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        net = DQNNetwork(obs_size=11, action_size=4).to(device)
        checkpoint = torch.load(path, map_location=device)
        net.load_state_dict(checkpoint["online_net"])
        net.eval()

        def dqn_policy(obs):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            with torch.no_grad():
                q_values = net(obs_t)
            return q_values.argmax(dim=1).item()

        return dqn_policy

    def _load_ppo_policy(self, path):
        """Load a stable-baselines3 PPO checkpoint and return a policy function."""
        try:
            from stable_baselines3 import PPO
            model = PPO.load(path)

            def ppo_policy(obs):
                action, _ = model.predict(obs, deterministic=True)
                return int(action)

            return ppo_policy
        except Exception as e:
            print(f"[League] Failed to load PPO snapshot {path}: {e}")
            return None

    def __len__(self):
        return len(self.snapshots)


# ── Self-Play Environment ─────────────────────────────────────────────────────

class SelfPlayEnv(PokemonEnv):
    """
    Wraps PokemonEnv so that the opponent acts using a policy from the
    LeagueManager instead of choosing moves randomly.

    The learning agent still plays as the 'player' side.
    The opponent policy is resampled from the league at the start of each episode.

    Usage:
        league = LeagueManager()
        env = SelfPlayEnv(league)

        # Works as a drop-in replacement for PokemonEnv:
        obs = env.reset()
        obs, reward, done, info = env.step(action)
    """

    def __init__(self, league: LeagueManager):
        super().__init__()
        self.league = league
        self.opponent_policy = None     # set fresh each episode in reset()

    def reset(self):
        obs = super().reset()
        # Sample a new opponent policy for this episode from the league
        self.opponent_policy = self.league.sample_opponent()
        policy_type = "random" if self.opponent_policy is None else "league"
        # Uncomment the line below for verbose episode logging:
        # print(f"[SelfPlay] New episode — opponent policy: {policy_type}")
        return obs

    def step(self, action):
        """
        Overrides the parent step to use the league opponent policy
        instead of np.random.randint for the opponent's action.
        """
        if self.done:
            return self._get_obs(), 0, self.done, {}

        reward = 0
        battle_log = []

        # Player attack -------------------------------------------------------
        valid_moves = [i for i in range(len(self.current_pp)) if self.current_pp[i] > 0]

        player_can_move = self._process_status("player", battle_log)

        if len(valid_moves) == 0:
            move_name = "Struggle"
            damage = 0.5 * 0.2
            player_hit = True
            self.player_hp -= 0.1
            battle_log.append(f"{self.player_name} used Struggle! It hurt itself!")

        elif not player_can_move:
            move_name = "None"
            damage = 0
            player_hit = False

        else:
            if self.current_pp[action] <= 0:
                action = np.random.choice(valid_moves)

            move = self.move_data[action]
            move_name = move["name"]
            move_type = move["move_type"]
            move_effect = move.get("effect", None)
            effectiveness = self.type_chart.get(move_type, {}).get(self.opponent_type, 1.0)
            self.current_pp[action] -= 1

            if move["power"] == 0:
                damage = 0
                player_hit = False
                battle_log.append(f"{self.player_name} used {move_name}!")
                if np.random.rand() < move["accuracy"]:
                    player_hit = True
                    if move_effect:
                        applied = self._apply_status("opponent", move_effect, battle_log)
                        if applied:
                            reward += 1.0
                else:
                    battle_log.append(f"{self.player_name}'s {move_name} missed!")
            else:
                battle_log.append(f"{self.player_name} used {move_name}!")
                if np.random.rand() < move["accuracy"]:
                    burn_multiplier = 0.5 if self.player_status == "burn" else 1.0
                    damage = move["power"] * 0.2 * effectiveness * burn_multiplier
                    player_hit = True
                    if effectiveness == 0:
                        battle_log.append(f"{move_name} has no effect!")
                    elif effectiveness > 1.0:
                        battle_log.append(f"{move_name} was super effective!")
                    elif effectiveness < 1.0:
                        battle_log.append(f"{move_name} is not very effective...")
                else:
                    damage = 0
                    player_hit = False
                    battle_log.append(f"{self.player_name}'s attack missed!")

        self.opponent_hp -= damage

        # Opponent attack — KEY DIFFERENCE: uses league policy ----------------
        valid_opp_moves = [i for i in range(len(self.opponent_pp)) if self.opponent_pp[i] > 0]

        opponent_can_move = self._process_status("opponent", battle_log)

        if len(valid_opp_moves) == 0:
            opp_move_name = "Struggle"
            opp_damage = 0.5 * 0.2
            opponent_hit = True
            self.opponent_hp -= 0.1
            battle_log.append(f"{self.opponent_name} used Struggle! It hurt itself!")

        elif not opponent_can_move:
            opp_move_name = "None"
            opp_damage = 0
            opponent_hit = False

        else:
            # ── League policy picks the opponent's action ──────────────────
            if self.opponent_policy is not None:
                # Build the opponent's view of the battle (its obs from its own
                # perspective: its HP is "player", learning agent's HP is "opponent")
                opp_obs = self._get_opponent_obs()
                opp_action = self.opponent_policy(opp_obs)
            else:
                # Random fallback (early training or random opponent slot)
                opp_action = np.random.randint(0, 4)

            if self.opponent_pp[opp_action] <= 0:
                opp_action = np.random.choice(valid_opp_moves)

            opponent_move = self.opponent_move_data[opp_action]
            opp_move_name = opponent_move["name"]
            opp_move_type = opponent_move["move_type"]
            opp_move_effect = opponent_move.get("effect", None)
            opp_effectiveness = self.type_chart.get(opp_move_type, {}).get(self.player_type, 1.0)
            self.opponent_pp[opp_action] -= 1

            if opponent_move["power"] == 0:
                opp_damage = 0
                opponent_hit = False
                battle_log.append(f"{self.opponent_name} used {opp_move_name}!")
                if np.random.rand() < opponent_move["accuracy"]:
                    opponent_hit = True
                    if opp_move_effect:
                        self._apply_status("player", opp_move_effect, battle_log)
                else:
                    battle_log.append(f"{self.opponent_name}'s {opp_move_name} missed!")
            else:
                battle_log.append(f"{self.opponent_name} used {opp_move_name}!")
                if np.random.rand() < opponent_move["accuracy"]:
                    opp_burn_multiplier = 0.5 if self.opponent_status == "burn" else 1.0
                    opp_damage = opponent_move["power"] * 0.2 * opp_effectiveness * opp_burn_multiplier
                    opponent_hit = True
                    if opp_effectiveness == 0:
                        battle_log.append(f"{opp_move_name} has no effect!")
                    elif opp_effectiveness > 1.0:
                        battle_log.append(f"{opp_move_name} was super effective!")
                    elif opp_effectiveness < 1.0:
                        battle_log.append(f"{opp_move_name} is not very effective...")
                else:
                    opp_damage = 0
                    opponent_hit = False
                    battle_log.append(f"{self.opponent_name}'s attack missed!")

        self.player_hp -= opp_damage
        

        self.player_hp  = max(self.player_hp, 0)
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

        info = {
            "player_move":     move_name,
            "opponent_move":   opp_move_name,
            "player_hit":      player_hit,
            "opponent_hit":    opponent_hit,
            "player_status":   self.player_status,
            "opponent_status": self.opponent_status,
            "battle_log":      battle_log,
        }

        obs = self._get_obs()
        if np.any(np.isnan(obs)):
            obs = np.nan_to_num(obs)

        return obs, reward, self.done, info

    def _get_opponent_obs(self):
        """
        Returns the battle state from the OPPONENT'S perspective.
        This is what gets fed to the league policy so it can make a
        sensible decision — its own HP should read as 'player HP', etc.
        """
        player_type_id   = self.type_to_id[self.opponent_type]
        opponent_type_id = self.type_to_id[self.player_type]
        opponent_name_id = self.name_to_id[self.player_name]

        player_status_id   = self.status_to_id[self.opponent_status]
        opponent_status_id = self.status_to_id[self.player_status]

        obs = np.array([
            self.opponent_hp / self.opponent_max_hp,    # its own HP
            self.player_hp   / self.player_max_hp,      # the learning agent's HP

            player_type_id   / len(self.type_to_id),
            opponent_type_id / len(self.type_to_id),

            opponent_name_id / len(self.name_to_id),

            self.opponent_pp[0] / self.opponent_move_data[0]["pp"],
            self.opponent_pp[1] / self.opponent_move_data[1]["pp"],
            self.opponent_pp[2] / self.opponent_move_data[2]["pp"],
            self.opponent_pp[3] / self.opponent_move_data[3]["pp"],

            player_status_id   / len(self.status_to_id),
            opponent_status_id / len(self.status_to_id),
        ], dtype=np.float32)

        return np.clip(obs, 0, 1)