from pokemon_env import PokemonEnv
from selfplay_env import SelfPlayEnv, LeagueManager
from stable_baselines3 import PPO
from dqn_agent import DQNAgent

LEAGUE_DIR = "league"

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

    while not done:
        print(f"\nTurn {turn}")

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
            print(line)

        print(f"\nHP:")
        print(f"Player:   {env.player_hp:.1f}")
        print(f"Opponent: {env.opponent_hp:.1f}")

        turn += 1

    print("\n=== Battle Finished ===")
    if env.player_hp > env.opponent_hp:
        print("PPO Wins!")
    else:
        print("DQN Wins!")

if __name__ == "__main__":
    main()