"""
play.py – Watch trained agents compete in Energy Hunters.

Loads trained PPO models from ./models/ and runs visual episodes.
Agents without a trained model act randomly.

Usage:
    python play.py
    python play.py --episodes 5
"""

import sys
import os
import time
import argparse

import pygame
from stable_baselines3 import PPO

from envs import parallel_env


MODELS_DIR = "models"


def load_models(agents):
    """Load trained models for each agent (if available)."""
    models = {}
    for agent in agents:
        path = os.path.join(MODELS_DIR, agent)
        if os.path.exists(path + ".zip"):
            print(f"  [OK] Loaded model for {agent}")
            models[agent] = PPO.load(path)
        else:
            print(f"  [!!] No model for {agent} - will act randomly")
    return models


def play(n_episodes=3):
    """Run n_episodes visual games."""
    env = parallel_env(render_mode="human")
    agents = env.possible_agents

    print("\n" + "=" * 50)
    print("  ENERGY HUNTERS - Play Mode")
    print("=" * 50)
    models = load_models(agents)
    print()

    for episode in range(1, n_episodes + 1):
        print(f"  Episode {episode}/{n_episodes}")
        obs, _ = env.reset()
        step = 0

        env.render()

        while env.agents:
            # Handle window close
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    pygame.quit()
                    sys.exit()

            actions = {}
            for agent in env.agents:
                if agent in models:
                    action, _ = models[agent].predict(obs[agent], deterministic=True)
                    actions[agent] = int(action)
                else:
                    actions[agent] = env.action_spaces[agent].sample()

            obs, rewards, terms, truncs, infos = env.step(actions)
            env.render()
            step += 1

        # Print results
        print(f"    Finished after {step} steps:")
        for agent, score in sorted(env.scores.items(), key=lambda x: -x[1]):
            name = env.AGENT_NAMES[agent]
            print(f"      {name}: {score} batteries")

        env.render_game_over()
        time.sleep(1)

    env.close()
    pygame.quit()
    print("\n  Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch Energy Hunters agents play")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of episodes to play")
    args = parser.parse_args()
    play(n_episodes=args.episodes)
