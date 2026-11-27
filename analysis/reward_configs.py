"""Reward configurations for the RL sweep of P4. All keep the structure:
    R = base(event) + gamma Phi(s') - Phi(s),   Phi = -k [ (1-alpha)(C + d_obj) + alpha d_goal ]
(env 1: alpha = 0 always, so Phi = -k d_obj). 
"""

from __future__ import annotations

import reward_variants as V

G = 0.99


def scaled(f, c):
    """c * R: same optimal policy (positive scaling), but keeps TD errors O(1) for DQN's Huber loss."""
    def r(*a):
        return c * f(*a)
    return r


ENV1 = {
    "lit":        V.her_env1,                                           # literal proposal
    "k0":         V.make_env1(-1, 100, -100, 0, G),                     # reduction: base only (no distance term)
    "k1":         V.make_env1(-1, 100, -100, 1, G),                     # reference PBRS
    "k3":         V.make_env1(-1, 100, -100, 3, G),
    "k1_nostep":  V.make_env1(0, 100, -100, 1, G),                      # reduction: no step cost
    "k1_crash10": V.make_env1(-1, 100, -10, 1, G),                      # weak crash penalty
    "k3_nostep":  V.make_env1(0, 100, -100, 3, G),                      # round 2 combinations
    "k1_nostep_crash200": V.make_env1(0, 100, -200, 1, G),
    "k1_nostep_goal200":  V.make_env1(0, 200, -100, 1, G),
    "k1_x0.1":    scaled(V.make_env1(-1, 100, -100, 1, G), 0.1),        # round 3: reward scale
    "k1_x0.01":   scaled(V.make_env1(-1, 100, -100, 1, G), 0.01),
    "k1_nostep_x0.01": scaled(V.make_env1(0, 100, -100, 1, G), 0.01),
    "k3_x0.01":   scaled(V.make_env1(-1, 100, -100, 3, G), 0.01),
    "k0_x0.01":   scaled(V.make_env1(-1, 100, -100, 0, G), 0.01),
    "k0_x0.1":    scaled(V.make_env1(-1, 100, -100, 0, G), 0.1),
    "k3_x0.1":    scaled(V.make_env1(-1, 100, -100, 3, G), 0.1),
    "k1_nostep_x0.1": scaled(V.make_env1(0, 100, -100, 1, G), 0.1),
    "k1_g1_x0.1": scaled(V.make_env1(-1, 100, -100, 1, G, +1, "steps", False), 0.1),
    "k1_g1":      V.make_env1(-1, 100, -100, 1, G, +1, "steps", False), # her d(s)-d(s') (gamma=1 form)
}

ENV2 = {
    "lit":        V.make_her_env2("s"),
    "k0":         V.make_env2(gamma=G, k=0.0),                          # reduction: base only (sparse)
    "C48_k1":     V.make_env2(gamma=G, C=48.0, k=1.0),                  # reference PBRS
    "C0_k1":      V.make_env2(gamma=G, C=0.0, k=1.0),                   # reduction: no stage offset
    "C48_k3":     V.make_env2(gamma=G, C=48.0, k=3.0),
    "via_k1":     V.make_env2(gamma=G, k=1.0, stage="via"),             # object-specific C
    "C48_k1_obsterm": V.make_env2(gamma=G, C=48.0, k=1.0, terminal_phi="state"),
    "C48_k1_nostep":  V.make_env2(gamma=G, C=48.0, k=1.0, step=0.0),
}

ENV2.update({  # round 2: everything x0.1 (the scale that worked in env 1)
    "k0_x0.1":       scaled(V.make_env2(gamma=G, k=0.0), 0.1),
    "C48_k1_x0.1":   scaled(V.make_env2(gamma=G, C=48.0, k=1.0), 0.1),
    "C0_k1_x0.1":    scaled(V.make_env2(gamma=G, C=0.0, k=1.0), 0.1),
    "C48_k3_x0.1":   scaled(V.make_env2(gamma=G, C=48.0, k=3.0), 0.1),
    "via_k1_x0.1":   scaled(V.make_env2(gamma=G, k=1.0, stage="via"), 0.1),
    "C48_k1_obsterm_x0.1": scaled(V.make_env2(gamma=G, C=48.0, k=1.0, terminal_phi="state"), 0.1),
    "C48_k1_nostep_x0.1":  scaled(V.make_env2(gamma=G, C=48.0, k=1.0, step=0.0), 0.1),
    "C48_k1_g1_x0.1":      scaled(V.make_env2(gamma=1.0, C=48.0, k=1.0), 0.1),
})

CONFIGS = {1: ENV1, 2: ENV2, 3: dict(ENV2)}

# the reward actually used by the env (session2_warehouse/recompensa.py): --cfg final
import recompensa as _R  # noqa: E402
for _e in (1, 2, 3):
    CONFIGS[_e]["final"] = getattr(_R, f"recompensa_{_e}")