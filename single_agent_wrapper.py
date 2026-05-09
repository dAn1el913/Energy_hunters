"""
single_agent_wrapper.py – Wraps the PettingZoo ParallelEnv so that
a single agent can be trained with Stable-Baselines3.

Other agents act randomly (or use pre-trained models if provided).
"""

import numpy as np
import gymnasium as gym


class SingleAgentWrapper(gym.Env):
    """
    Wraps EnergyHuntersEnv for single-agent SB3 training.

    Parameters
    ----------
    env : EnergyHuntersEnv
        The parallel environment instance.
    agent_name : str
        Which agent this wrapper controls (e.g. "agent_0").
    opponent_models : dict, optional
        Mapping of agent_name -> trained SB3 model for opponents.
        Agents not in this dict act randomly.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, env, agent_name, opponent_models=None):
        super().__init__()
        self.env = env
        self.agent_name = agent_name
        self.opponent_models = opponent_models or {}

        self.action_space = env.action_spaces[agent_name]
        self.observation_space = env.observation_spaces[agent_name]

        self._last_obs = None

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        return obs[self.agent_name], {}

    def step(self, action):
        actions = {}
        for agent in self.env.agents:
            if agent == self.agent_name:
                actions[agent] = int(action)
            elif agent in self.opponent_models:
                # Use trained opponent model
                obs_input = self._last_obs.get(agent)
                if obs_input is not None:
                    a, _ = self.opponent_models[agent].predict(
                        obs_input, deterministic=False
                    )
                    actions[agent] = int(a)
                else:
                    actions[agent] = self.env.action_spaces[agent].sample()
            else:
                # Random action
                actions[agent] = self.env.action_spaces[agent].sample()

        obs, rewards, terms, truncs, infos = self.env.step(actions)
        self._last_obs = obs

        done = terms.get(self.agent_name, False) or truncs.get(self.agent_name, False)

        agent_obs = obs.get(
            self.agent_name,
            np.zeros(self.observation_space.shape, dtype=np.float32)
        )
        agent_rew = rewards.get(self.agent_name, 0.0)

        return agent_obs, agent_rew, done, False, {}

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()
