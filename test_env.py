"""
test_env.py – Quick test: run the environment with random actions + rendering.

Usage:
    python test_env.py
"""

import sys
import numpy as np
import pygame

from envs import parallel_env


def main():
    env = parallel_env(render_mode="human")
    obs, _ = env.reset()

    print("Energy Hunters - Random Agent Test")
    print("Close the window or press Ctrl+C to exit.\n")

    step = 0
    running = True

    while running and env.agents:
        # Handle quit
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

        if not running:
            break

        actions = {
            agent: env.action_spaces[agent].sample()
            for agent in env.agents
        }

        obs, rewards, terms, truncs, infos = env.step(actions)
        env.render()
        step += 1

        if step % 50 == 0:
            alive = len(env.agents)
            print(f"  Step {step} | Alive: {alive} | "
                  f"Scores: {dict(env.scores)}")

    print(f"\nGame ended after {step} steps.")
    print("Final scores:")
    for agent in env.possible_agents:
        print(f"  {agent}: {env.scores[agent]} batteries")

    env.render_game_over()
    env.close()


if __name__ == "__main__":
    main()
