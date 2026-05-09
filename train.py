"""
train.py – Sequential self-play training for Energy Hunters.

Each agent is trained with PPO against random opponents first,
then against previously-trained agents in later rounds.

Usage:
    python train.py
"""

import os
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from envs import parallel_env
from single_agent_wrapper import SingleAgentWrapper


TIMESTEPS_PER_AGENT = 300_000
MODELS_DIR = "models"
LOG_DIR = "logs"


def make_wrapped_env(agent_name, opponent_models=None, render=False):
    """Create a single-agent wrapped environment for SB3 training."""
    base = parallel_env(render_mode="human" if render else None)
    wrapped = SingleAgentWrapper(base, agent_name, opponent_models=opponent_models)
    return Monitor(wrapped)


def train():
    """Run the self-play training loop."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    trained_models = {}

    for round_idx in range(2):  # Two rounds of self-play
        for agent in ["agent_0", "agent_1", "agent_2"]:
            print(f"\n{'=' * 60}")
            print(f"  Round {round_idx + 1} | Training: {agent}")
            print(f"{'=' * 60}")

            # Load previously trained opponents (if any)
            opponents = {}
            for other in ["agent_0", "agent_1", "agent_2"]:
                if other != agent and other in trained_models:
                    opponents[other] = trained_models[other]

            env = make_wrapped_env(agent, opponent_models=opponents)

            model_path = os.path.join(MODELS_DIR, agent)

            if round_idx > 0 and os.path.exists(model_path + ".zip"):
                print(f"  Loading existing model for continued training...")
                model = PPO.load(model_path, env=env)
            else:
                model = PPO(
                    "MlpPolicy",
                    env,
                    verbose=1,
                    learning_rate=3e-4,
                    n_steps=2048,
                    batch_size=64,
                    n_epochs=10,
                    gamma=0.99,
                    gae_lambda=0.95,
                    clip_range=0.2,
                    ent_coef=0.01,
                    tensorboard_log=LOG_DIR,
                )

            checkpoint_cb = CheckpointCallback(
                save_freq=50_000,
                save_path=os.path.join(MODELS_DIR, "checkpoints", agent),
                name_prefix=f"round{round_idx}",
            )

            model.learn(
                total_timesteps=TIMESTEPS_PER_AGENT,
                callback=checkpoint_cb,
                reset_num_timesteps=(round_idx == 0),
                tb_log_name=agent,
            )

            model.save(model_path)
            trained_models[agent] = model
            env.close()
            print(f"  Saved {model_path}.zip")

    print("\n" + "=" * 60)
    print("  Training complete! Models saved to ./models/")
    print("  Run `python play.py` to watch them play.")
    print("=" * 60)


if __name__ == "__main__":
    train()
