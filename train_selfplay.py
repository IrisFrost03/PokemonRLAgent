"""
train_selfplay.py
─────────────────
Trains a PPO agent and a DQN agent simultaneously against a shared league.

Timeline each cycle (default: 2000 steps):
  1. PPO trains for `ppo_steps` steps inside SelfPlayEnv
  2. DQN trains for `dqn_episodes` episodes inside SelfPlayEnv
  3. Both agents are snapshotted into the shared league pool
  4. Repeat

Because both snapshots go into the same pool, later cycles will see each
agent occasionally face the other's past self — they specialise against
genuinely different playstyles.

Quick start:
    pip install stable-baselines3 torch gym
    python train_selfplay.py
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from pokemon_env import PokemonEnv
from selfplay_env import SelfPlayEnv, LeagueManager
from dqn_agent import DQNAgent


# ── Config ────────────────────────────────────────────────────────────────────

LEAGUE_DIR        = "league"
TOTAL_CYCLES      = 20          # how many snapshot cycles to run
PPO_STEPS_PER_CYCLE  = 2_000   # PPO timesteps per cycle
DQN_EPISODES_PER_CYCLE = 50    # DQN episodes per cycle
SNAPSHOT_EVERY_N_CYCLES = 1    # snapshot both agents every N cycles

DQN_MAX_STEPS_PER_EP = 200     # safety cap so episodes don't run forever


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_selfplay_env(league):
    """Factory used by stable-baselines3's vectorised env wrapper."""
    def _init():
        return SelfPlayEnv(league)
    return _init


def evaluate(agent_policy_fn, n_episodes=20):
    """
    Run the given policy against a random opponent in the base env.
    Returns win-rate and mean reward — a clean way to track progress
    that isn't inflated by self-play opponent quality.
    """
    env = PokemonEnv()
    wins, total_reward = 0, 0.0

    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action = agent_policy_fn(obs)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
        total_reward += ep_reward
        if env.player_hp > 0 and env.opponent_hp <= 0:
            wins += 1

    return wins / n_episodes, total_reward / n_episodes


# ── Main training loop ────────────────────────────────────────────────────────

def main():
    os.makedirs(LEAGUE_DIR, exist_ok=True)
    league = LeagueManager(league_dir=LEAGUE_DIR, initial_random_prob=0.2)

    # ── Initialise PPO ────────────────────────────────────────────────────────
    # SB3 needs a vectorised env; we wrap SelfPlayEnv in a lambda so the
    # league reference is captured correctly.
    ppo_env = make_vec_env(make_selfplay_env(league), n_envs=1)
    ppo_agent = PPO(
        "MlpPolicy",
        ppo_env,
        verbose=0,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
    )

    # ── Initialise DQN ────────────────────────────────────────────────────────
    dqn_agent = DQNAgent(
        obs_size=11,
        action_size=4,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.997,
        batch_size=64,
        target_update=200,
        buffer_capacity=50_000,
    )
    dqn_env = SelfPlayEnv(league)   # DQN uses its own env instance

    print("=" * 60)
    print("Starting self-play training")
    print(f"  Cycles:            {TOTAL_CYCLES}")
    print(f"  PPO steps/cycle:   {PPO_STEPS_PER_CYCLE}")
    print(f"  DQN episodes/cycle:{DQN_EPISODES_PER_CYCLE}")
    print(f"  League dir:        {LEAGUE_DIR}/")
    print("=" * 60)

    total_ppo_steps = 0
    total_dqn_steps = 0

    for cycle in range(1, TOTAL_CYCLES + 1):
        print(f"\n─── Cycle {cycle}/{TOTAL_CYCLES} ───────────────────────────────")

        # ── PPO training phase ────────────────────────────────────────────────
        ppo_agent.learn(total_timesteps=PPO_STEPS_PER_CYCLE, reset_num_timesteps=False)
        total_ppo_steps += PPO_STEPS_PER_CYCLE
        print(f"[PPO] Trained to {total_ppo_steps} total steps")

        # ── DQN training phase ────────────────────────────────────────────────
        dqn_rewards = []
        for ep in range(DQN_EPISODES_PER_CYCLE):
            obs = dqn_env.reset()
            done = False
            ep_reward = 0.0
            steps = 0

            while not done and steps < DQN_MAX_STEPS_PER_EP:
                action = dqn_agent.select_action(obs)
                next_obs, reward, done, _ = dqn_env.step(action)
                dqn_agent.store(obs, action, reward, next_obs, float(done))
                dqn_agent.train_step()
                obs = next_obs
                ep_reward += reward
                steps += 1
                total_dqn_steps += 1

            dqn_rewards.append(ep_reward)

        mean_dqn_reward = np.mean(dqn_rewards)
        print(f"[DQN] {DQN_EPISODES_PER_CYCLE} episodes — mean reward: {mean_dqn_reward:.2f} | ε: {dqn_agent.epsilon:.3f}")

        # ── Snapshot both agents into the league ──────────────────────────────
        if cycle % SNAPSHOT_EVERY_N_CYCLES == 0:
            ppo_path = os.path.join(LEAGUE_DIR, f"ppo_step_{total_ppo_steps}")
            dqn_path = os.path.join(LEAGUE_DIR, f"dqn_step_{total_dqn_steps}.pt")

            ppo_agent.save(ppo_path)
            dqn_agent.save(dqn_path)

            league.add_snapshot("ppo", ppo_path + ".zip", total_ppo_steps)
            league.add_snapshot("dqn", dqn_path, total_dqn_steps)

            print(f"[League] Pool size: {len(league)} snapshots")

        # ── Periodic evaluation against random opponent ───────────────────────
        if cycle % 5 == 0:
            # PPO policy wrapper
            def ppo_policy(obs):
                action, _ = ppo_agent.predict(obs, deterministic=True)
                return int(action)

            # DQN policy wrapper
            def dqn_policy(obs):
                return dqn_agent.select_action(obs, greedy=True)

            ppo_wr, ppo_r = evaluate(ppo_policy)
            dqn_wr, dqn_r = evaluate(dqn_policy)

            print(f"\n  [Eval vs random opponent — {20} episodes each]")
            print(f"  PPO  win-rate: {ppo_wr:.0%}  mean reward: {ppo_r:.2f}")
            print(f"  DQN  win-rate: {dqn_wr:.0%}  mean reward: {dqn_r:.2f}")

    # ── Final save ────────────────────────────────────────────────────────────
    ppo_agent.save(os.path.join(LEAGUE_DIR, "ppo_final"))
    dqn_agent.save(os.path.join(LEAGUE_DIR, "dqn_final.pt"))

    print("\n" + "=" * 60)
    print("Training complete.")
    print(f"  Final models saved to {LEAGUE_DIR}/")
    print(f"  League pool: {len(league)} snapshots")
    print("=" * 60)


if __name__ == "__main__":
    main()