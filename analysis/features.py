"""Plumbing for the state representation. Which features to compute is a design decision
and lives in your phi(obs); this file only connects it to the env.

    env = FeatureWrapper(make_env(2, recompensa=r2), phi, dim)   # works with own agents and SB3
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from common import W  # noqa: F401  (puts the session-2 code on sys.path)


class FeatureWrapper(gym.ObservationWrapper):
    def __init__(self, env, phi, dim, low=-np.inf, high=np.inf):
        super().__init__(env)
        self.phi = phi
        self.observation_space = gym.spaces.Box(low=low, high=high, shape=(dim,), dtype=np.float32)

    def observation(self, obs):
        return np.asarray(self.phi(obs), dtype=np.float32)


def raw_scaled(obs):
    """The 11 raw components with positions divided by 10 (the identity, up to scale)."""
    x = np.asarray(obs, dtype=np.float32).copy()
    x[:8] /= W.WIDTH
    return x

