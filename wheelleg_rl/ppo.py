from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import PpoCfg


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ELU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, num_obs: int, num_act: int, cfg: PpoCfg):
        super().__init__()
        self.actor = _mlp(num_obs, cfg.hidden_dims, num_act)
        self.critic = _mlp(num_obs, cfg.hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((num_act,), math.log(cfg.init_noise_std)))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)

    def forward(self, obs: torch.Tensor):
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        value = self.critic(obs).squeeze(-1)
        return mean, std, value

    @torch.no_grad()
    def act(self, obs: torch.Tensor):
        mean, std, value = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        return action.clamp(-1.0, 1.0), logp, value

    @torch.no_grad()
    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        mean, std, value = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return logp, entropy, value


class RolloutBuffer:
    def __init__(self, num_steps: int, nenv: int, num_obs: int, num_act: int, device: torch.device):
        self.obs = torch.zeros(num_steps, nenv, num_obs, device=device)
        self.actions = torch.zeros(num_steps, nenv, num_act, device=device)
        self.logp = torch.zeros(num_steps, nenv, device=device)
        self.values = torch.zeros(num_steps, nenv, device=device)
        self.next_values = torch.zeros(num_steps, nenv, device=device)
        self.rewards = torch.zeros(num_steps, nenv, device=device)
        self.terminated = torch.zeros(num_steps, nenv, device=device, dtype=torch.bool)
        self.step = 0

    def add(self, obs, actions, logp, values, next_values, rewards, terminated):
        i = self.step
        self.obs[i] = obs
        self.actions[i] = actions
        self.logp[i] = logp
        self.values[i] = values
        self.next_values[i] = next_values
        self.rewards[i] = rewards
        self.terminated[i] = terminated
        self.step += 1

    def compute_gae(self, gamma: float, lam: float):
        t_steps, nenv = self.rewards.shape
        adv = torch.zeros_like(self.rewards)
        last = torch.zeros(nenv, device=self.rewards.device)
        for t in reversed(range(t_steps)):
            cont = (~self.terminated[t]).float()
            delta = self.rewards[t] + gamma * self.next_values[t] * cont - self.values[t]
            last = delta + gamma * lam * cont * last
            adv[t] = last
        returns = adv + self.values
        return adv, returns

    def flatten(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(-1, *tensor.shape[2:])
