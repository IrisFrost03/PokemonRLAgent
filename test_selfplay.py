from selfplay_env import SelfPlayEnv, LeagueManager
from dqn_agent import DQNAgent

EPISODES = 20

def main():
    league = LeagueManager()
    env = SelfPlayEnv(league)

    agent = DQNAgent()
    agent.load("league/dqn_final.pt")
    agent.epsilon = 0.0

    wins = 0

    for ep in range(EPISODES):
        obs = env.reset()
        done = False

        while not done:
            action = agent.select_action(obs, greedy=True)
            obs, reward, done, info = env.step(action)

        if env.player_hp > 0 and env.opponent_hp <= 0:
            wins += 1

        print(f"\nEpisode {ep+1}")
        for line in info["battle_log"]:
            print(line)

    print("\n=== SELF-PLAY TEST RESULTS ===")
    print(f"Win rate: {wins}/{EPISODES} = {wins/EPISODES:.2f}")

if __name__ == "__main__":
    main()