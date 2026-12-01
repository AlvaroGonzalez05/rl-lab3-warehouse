"""DQN extensions on top of stable-baselines3's DQN (Unit 5.2 and the Unit 6 map).

SB3's DQN is vanilla. Its target is

    y = R + gamma * max_a' q̂(S', a', w-)

with w- the target network. Here:

* Double DQN: the online network picks the action and the target network scores it,

    y = R + gamma * q̂(S', argmax_a' q̂(S', a', w), w-)

* Dueling head: q̂(s, a) = v(s) + A(s, a) - mean_a A(s, a), with v and A sharing the hidden layers.
"""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from torch import nn
from torch.nn import functional as F

class VariantDQN(DQN):
    """DQN with an optional Double DQN target."""

    def __init__(self, *args, double=False, **kwargs):
        self.double = double
        super().__init__(*args, **kwargs)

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


