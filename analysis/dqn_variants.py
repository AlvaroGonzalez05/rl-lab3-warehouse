"""DQN extensions on top of stable-baselines3's DQN (Unit 5.2 and the Unit 6 map).

SB3's DQN is vanilla. Its target is

    y = R + gamma * max_a' q̂(S', a', w-)

with w- the target network. Here:

* Double DQN: the online network picks the action and the target network scores it,

    y = R + gamma * q̂(S', argmax_a' q̂(S', a', w), w-)

* Action masking: PICK only when can_pick = 1 and DROP only when can_drop = 1. The mask applies to the
  greedy action, to the random action of epsilon-greedy and to the max (or argmax) in the target.
* Dueling head: q̂(s, a) = v(s) + A(s, a) - mean_a A(s, a), with v and A sharing the hidden layers.
* transplant: copies a trained network into a new one for the next env (curriculum).
"""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from torch import nn
from torch.nn import functional as F

PICK, DROP = 4, 5


class VariantDQN(DQN):
    """DQN with an optional Double DQN target and action masking.

    mask_cols = (column of can_pick, column of can_drop or None) in the feature vector.
    """

    def __init__(self, *args, double=False, mask_cols=None, **kwargs):
        self.double = double
        self.mask_cols = mask_cols
        super().__init__(*args, **kwargs)

    def allowed(self, obs):
        """(batch, actions) boolean tensor: True where the action can be chosen."""
        ok = th.ones(obs.shape[0], int(self.action_space.n), dtype=th.bool, device=obs.device)
        pick, drop = self.mask_cols
        ok[:, PICK] = obs[:, pick] > 0.5
        if drop is not None and self.action_space.n > DROP:
            ok[:, DROP] = obs[:, drop] > 0.5
        return ok

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if self.mask_cols is None:
            return super().predict(observation, state, episode_start, deterministic)
        obs = np.asarray(observation, dtype=np.float32)
        single = obs.ndim == 1
        obs = th.as_tensor(obs.reshape(1, -1) if single else obs, device=self.device)
        ok = self.allowed(obs)
        if not deterministic and np.random.rand() < self.exploration_rate:
            action = np.array([np.random.choice(np.flatnonzero(row)) for row in ok.cpu().numpy()])
        else:
            with th.no_grad():
                q = self.q_net(obs).masked_fill(~ok, -th.inf)
            action = q.argmax(dim=1).cpu().numpy()
        return (action[0] if single else action), state

    def train(self, gradient_steps, batch_size=100):
        """SB3's DQN.train with the target computed as in the module docstring."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            gamma = data.discounts if data.discounts is not None else self.gamma  # gamma^n with n-step returns
            with th.no_grad():
                q_target = self.q_net_target(data.next_observations)
                q_choose = self.q_net(data.next_observations) if self.double else q_target
                if self.mask_cols is not None:
                    q_choose = q_choose.masked_fill(~self.allowed(data.next_observations), -th.inf)
                a_next = q_choose.argmax(dim=1, keepdim=True)
                y = data.rewards + (1 - data.dones) * gamma * q_target.gather(1, a_next)
            q = self.q_net(data.observations).gather(1, data.actions.long())
            loss = F.smooth_l1_loss(q, y)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


class DuelingHead(nn.Module):
    def __init__(self, n_in, n_actions, net_arch, activation_fn):
        super().__init__()
        self.trunk = nn.Sequential(*create_mlp(n_in, -1, net_arch, activation_fn))
        self.v = nn.Linear(net_arch[-1], 1)
        self.a = nn.Linear(net_arch[-1], n_actions)

    def forward(self, x):
        h = self.trunk(x)
        a = self.a(h)
        return self.v(h) + a - a.mean(dim=1, keepdim=True)


class DuelingQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_net = DuelingHead(self.features_dim, int(self.action_space.n), self.net_arch, self.activation_fn)


class DuelingPolicy(DQNPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


def transplant(src, src_names, dst, dst_names):
    """Copies the MLP of `src` into `dst` (online and target networks).

    Inputs are matched by feature name. A new input gets zero weights, so at first the copy ignores it.
    Hidden layers are copied as they are. Output rows are copied for the source's actions; a new action
    (DROP when going from env 1 to env 2) keeps its fresh weights and gets the mean bias of the others.
    """
    cols = [src_names.index(n) if n in src_names else None for n in dst_names]
    for net in ("q_net", "q_net_target"):
        s_layers = [m for m in getattr(src.policy, net).q_net if isinstance(m, nn.Linear)]
        d_layers = [m for m in getattr(dst.policy, net).q_net if isinstance(m, nn.Linear)]
        assert len(s_layers) == len(d_layers), "same hidden layers required"
        with th.no_grad():
            for i, (s, d) in enumerate(zip(s_layers, d_layers)):
                if i == 0:
                    d.weight.zero_()
                    for j, c in enumerate(cols):
                        if c is not None:
                            d.weight[:, j] = s.weight[:, c]
                    d.bias.copy_(s.bias)
                elif i == len(s_layers) - 1:
                    k = s.weight.shape[0]
                    d.weight[:k] = s.weight
                    d.bias[:k] = s.bias
                    d.bias[k:] = s.bias.mean()
                else:
                    d.weight.copy_(s.weight)
                    d.bias.copy_(s.bias)
