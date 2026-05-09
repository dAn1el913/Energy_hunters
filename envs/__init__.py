"""
envs package – exposes EnergyHuntersEnv and the PettingZoo parallel_env factory.
"""

from envs.energy_hunters_env import EnergyHuntersEnv


def parallel_env(**kwargs):
    """PettingZoo-style factory function."""
    return EnergyHuntersEnv(**kwargs)
