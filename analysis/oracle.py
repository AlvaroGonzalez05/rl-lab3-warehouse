"""Exact minimum number of steps for an episode (exhaustive shortest-path search on the 0.25 m lattice through the start).

Used only to score agents (extra steps over the optimum). It reads the map, so it is a measuring
tool: whether any of this goes into a reward or a feature is a design decision, not a default.

State = (i, j, held). Moves follow env.MOVES and collide with env.is_collision; pick and drop
use env.can_pick and env.in_delivery, so the geometry is the env's own.
"""

from __future__ import annotations

from collections import deque

from common import W, Episode

STEP = W.AGENT_STEP


def optimal_steps(env_id: int, ep: Episode, return_path: bool = False):
    """Fewest actions to finish ep with success. None if impossible."""
    x0, y0 = ep.start
    drop = W.ENTORNOS[env_id]["drop"]
    start = (0, 0, 0)
    parent = {start: None}
    q = deque([start])
    goal = None
    while q:
        s = q.popleft()
        i, j, held = s
        x, y = x0 + i * STEP, y0 + j * STEP
        nxt = []
        for (di, dj), a in (((0, 1), W.UP), ((0, -1), W.DOWN), ((-1, 0), W.LEFT), ((1, 0), W.RIGHT)):
            if not W.is_collision(x + di * STEP, y + dj * STEP):
                nxt.append(((i + di, j + dj, held), a))
        if not held and any(W.can_pick((x, y), o) for o in ep.objects):
            if not drop:
                parent[("done",)] = (s, W.PICK)
                goal = ("done",)
                break
            nxt.append(((i, j, 1), W.PICK))
        if held and W.in_delivery(x, y):
            parent[("done",)] = (s, W.DROP)
            goal = ("done",)
            break
        for t, a in nxt:
            if t not in parent:
                parent[t] = (s, a)
                q.append(t)
    if goal is None:
        return (None, []) if return_path else None
    actions = []
    s = goal
    while parent[s] is not None:
        s, a = parent[s]
        actions.append(a)
    actions.reverse()
    return (len(actions), actions) if return_path else len(actions)
