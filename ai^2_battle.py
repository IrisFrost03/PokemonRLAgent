from pokemon_env import PokemonEnv
from selfplay_env import SelfPlayEnv, LeagueManager
from stable_baselines3 import PPO
from dqn_agent import DQNAgent

import os
import time

LEAGUE_DIR = "league"
PLAYER_AI_NAME = "PPO"
OPPONENT_AI_NAME = "DQN"

# ── HP BAR + COLORS ─────────────────────────────────────────────
def colorize_text(line):
    reset = "\033[0m"

    colors = {
        "burn": "\033[91m",        # red
        "poison": "\x1b[38;5;57m",      # purple
        "paralysis": "\033[93m",   # yellow
        "sleep": "\x1b[38;5;12m",       # blue
        "confusion": "\x1b[38;5;213m",   # pink
        "super effective": "\033[90m",  # grey
        "not very effective": "\033[90m", # grey
    }

    for key, color in colors.items():
        if key in line.lower():
            return f"{color}{line}{reset}"

    return line


def render_hp_bar(current_hp, max_hp, bar_length=20):
    ratio = current_hp / max_hp
    filled = int(ratio * bar_length)
    empty = bar_length - filled

    bar = "#" * filled + "-" * empty

    # Color based on HP %
    if ratio > 0.5:
        color = "\033[92m"  # green
    elif ratio > 0.2:
        color = "\033[93m"  # yellow
    else:
        color = "\033[91m"  # red

    reset = "\033[0m"

    return f"{color}[{bar}]{reset} {ratio:.2f}"

def clear():
    os.system('cls' if os.name == 'nt' else 'clear')


def main():
    league = LeagueManager(league_dir=LEAGUE_DIR)

    # Load PPO
    ppo = PPO.load("league/ppo_final.zip")

    # Load DQN
    dqn = DQNAgent()
    dqn.load("league/dqn_final.pt")

    # Use self-play env so both sides behave consistently
    env = SelfPlayEnv(league)

    obs = env.reset()
    done = False
    turn = 1

    print("\n=== AI vs AI Battle ===\n")
    print(f"{PLAYER_AI_NAME} vs {OPPONENT_AI_NAME}\n")

    while not done:

        print("\n" + "="*40)
        print(f"Turn {turn}")
        print("="*40)

        # PPO = player
        ppo_action, _ = ppo.predict(obs, deterministic=True)

        # DQN = opponent
        dqn_action = dqn.select_action(obs, greedy=True)

        # Step environment (PPO is "player side")
        obs, reward, done, info = env.step(int(ppo_action))

        # Override opponent action display (optional clarity)
        info["opponent_ai_action"] = int(dqn_action)

        # Print battle log like your old env
        for line in info["battle_log"]:
            print(colorize_text(line))

        print(f"\nHP:")
        print(f"{env.player_name}:   {render_hp_bar(env.player_hp, env.player_max_hp)}")
        print(f"{env.opponent_name}: {render_hp_bar(env.opponent_hp, env.opponent_max_hp)}")

        time.sleep(1.2)  # ← pacing (feels like a real turn)

        turn += 1

    print("\n=== Battle Finished ===")

    if env.player_hp > env.opponent_hp:
        print(f"{PLAYER_AI_NAME} Wins!")
    elif env.opponent_hp > env.player_hp:
        print(f"{OPPONENT_AI_NAME} Wins!")
    else:
        print("It's a tie!")



if __name__ == "__main__":
    main()