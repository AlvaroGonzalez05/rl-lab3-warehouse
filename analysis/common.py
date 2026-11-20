"""Shared helpers: import path to the handout code and reproducible episode sets."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
CODE = PROJECT / "session2_warehouse"
RESULTS = Path(__file__).resolve().parent / "results"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import env as W  # noqa: E402

VALIDATION_SEED = 2627
TEST_SEED = 500001  # never used for decisions


def zero_reward(*_):
    return 0.0


def make_env(env_id: int, recompensa=zero_reward, max_steps=W.MAX_STEPS, render_mode=None):
    return W.WarehouseEnv(**W.ENTORNOS[env_id], recompensa=recompensa,
                          max_steps=max_steps, render_mode=render_mode)


@dataclass(frozen=True)
class Episode:
    start: tuple[float, float]
    objects: tuple[tuple[float, float], ...]


def episodes(env_id: int, n: int, seed: int = VALIDATION_SEED) -> list[Episode]:
    """The first n episodes after reset(seed=seed). step() never touches np_random,
    so the same seed gives the same starts (and, in env 3, objects) whatever the policy does."""
    env = make_env(env_id)
    out = []
    for k in range(n):
        env.reset(seed=seed) if k == 0 else env.reset()
        out.append(Episode(tuple(env.agent_pos), tuple(map(tuple, env.objects))))
    return out


def start_episode(env, ep: Episode):
    """Put an env in exactly the state of ep (objects included, also in env 3)."""
    obs, info = env.reset(options={"posicion": ep.start})
    env.objects = list(ep.objects)
    return env._get_obs(), info


def as_array(eps: list[Episode]) -> np.ndarray:
    return np.array([[*e.start, *np.ravel(e.objects)] for e in eps])
