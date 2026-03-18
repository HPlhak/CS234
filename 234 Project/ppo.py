from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


def fix_seeds(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


set_seed = fix_seeds


def _mlp(sizes: List[int], activation=nn.ReLU) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class PolicyNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, width: int = 64):
        super().__init__()
        self.encoder = _mlp([in_dim, width, width], activation=nn.ReLU)
        self.pi_head = nn.Linear(width, out_dim)
        self.vf_head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.pi_head(h), self.vf_head(h).squeeze(-1)

    def get_action_and_value(self, x: torch.Tensor, a: torch.Tensor | None = None):
        logits, val = self.forward(x)
        dist = Categorical(logits=logits)
        if a is None:
            a = dist.sample()
        return a, dist.log_prob(a), dist.entropy(), val

    def act_deterministic(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, val = self.forward(x)
        return torch.argmax(logits, dim=-1), val


ActorCritic = PolicyNet


@dataclass
class HyperParams:
    total_timesteps: int = 300000
    rollout_steps: int = 2048
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    update_epochs: int = 10
    minibatch_size: int = 64
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    device: str = "cpu"


PPOConfig = HyperParams


@dataclass
class _Step:
    obs: np.ndarray
    act: int
    lp: float
    rew: float
    done: bool
    val: float


class Trajectory:
    def __init__(self, horizon: int, obs_dim: int, device: str):
        self.horizon = horizon
        self.obs_dim = obs_dim
        self.device = device
        self._buf: List[_Step] = []

        self.adv: np.ndarray = np.zeros(horizon, dtype=np.float32)
        self.ret: np.ndarray = np.zeros(horizon, dtype=np.float32)

    def add(self, obs, act, lp, rew, done, val) -> None:
        self._buf.append(_Step(np.array(obs, dtype=np.float32), int(act), float(lp), float(rew), bool(done), float(val)))

    def is_full(self) -> bool:
        return len(self._buf) == self.horizon

    def reset(self) -> None:
        self._buf.clear()

    def compute_returns_and_advantages(self, last_val: float, last_done: bool, gamma: float, lam: float) -> None:
        n = len(self._buf)
        gae = 0.0
        for t in reversed(range(n)):
            s = self._buf[t]
            if t == n - 1:
                nxt_live = 1.0 - float(last_done)
                nxt_v = last_val
            else:
                nxt_live = 1.0 - float(self._buf[t + 1].done)
                nxt_v = self._buf[t + 1].val
            td = s.rew + gamma * nxt_v * nxt_live - s.val
            gae = td + gamma * lam * nxt_live * gae
            self.adv[t] = gae
        self.ret = self.adv[:n] + np.array([s.val for s in self._buf], dtype=np.float32)

    def get_tensors(self) -> Dict[str, torch.Tensor]:
        n = len(self._buf)
        dev = self.device
        obs_arr = np.stack([s.obs for s in self._buf])
        act_arr = np.array([s.act for s in self._buf], dtype=np.int64)
        lp_arr = np.array([s.lp for s in self._buf], dtype=np.float32)
        return {
            "obs": torch.tensor(obs_arr, dtype=torch.float32, device=dev),
            "actions": torch.tensor(act_arr, dtype=torch.long, device=dev),
            "logprobs": torch.tensor(lp_arr, dtype=torch.float32, device=dev),
            "advantages": torch.tensor(self.adv[:n], dtype=torch.float32, device=dev),
            "returns": torch.tensor(self.ret[:n], dtype=torch.float32, device=dev),
            "values": torch.tensor(
                np.array([s.val for s in self._buf], dtype=np.float32), dtype=torch.float32, device=dev
            ),
        }


RolloutBuffer = Trajectory


def _ppo_loss(ratio: torch.Tensor, adv: torch.Tensor, clip: float) -> torch.Tensor:
    return -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean()


class PPOAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: HyperParams):
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.net = PolicyNet(obs_dim, act_dim).to(self.dev)
        self.opt = optim.Adam(self.net.parameters(), lr=cfg.learning_rate)

    def _to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.tensor(obs, dtype=torch.float32, device=self.dev).unsqueeze(0)

    def select_action(self, obs: np.ndarray) -> Tuple[int, float, float]:
        with torch.no_grad():
            a, lp, _, v = self.net.get_action_and_value(self._to_tensor(obs))
        return int(a.item()), float(lp.item()), float(v.item())

    def predict_deterministic(self, obs: np.ndarray) -> int:
        with torch.no_grad():
            a, _ = self.net.act_deterministic(self._to_tensor(obs))
        return int(a.item())

    def get_value(self, obs: np.ndarray) -> float:
        with torch.no_grad():
            _, v = self.net.forward(self._to_tensor(obs))
        return float(v.item())

    def update(self, buf: Trajectory) -> Dict[str, float]:
        batch = buf.get_tensors()
        obs, acts, old_lps = batch["obs"], batch["actions"], batch["logprobs"]
        advs, rets = batch["advantages"], batch["returns"]

        if self.cfg.normalize_advantages:
            advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        idx = np.arange(obs.shape[0])
        records: Dict[str, List[float]] = {"pi": [], "vf": [], "ent": [], "tot": [], "kl": []}

        for _ in range(self.cfg.update_epochs):
            np.random.shuffle(idx)
            for s in range(0, len(idx), self.cfg.minibatch_size):
                mb = idx[s: s + self.cfg.minibatch_size].tolist()
                _, new_lp, ent, new_v = self.net.get_action_and_value(obs[mb], acts[mb])
                ratio = (new_lp - old_lps[mb]).exp()

                pi_l = _ppo_loss(ratio, advs[mb], self.cfg.clip_coef)
                vf_l = 0.5 * ((new_v - rets[mb]) ** 2).mean()
                ent_l = ent.mean()
                total = pi_l + self.cfg.vf_coef * vf_l - self.cfg.ent_coef * ent_l

                self.opt.zero_grad()
                total.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    kl = ((ratio - 1.0) - (new_lp - old_lps[mb])).mean().item()  # mb is already a list

                records["pi"].append(pi_l.item())
                records["vf"].append(vf_l.item())
                records["ent"].append(ent_l.item())
                records["tot"].append(total.item())
                records["kl"].append(kl)

        return {
            "policy_loss": float(np.mean(records["pi"])),
            "value_loss": float(np.mean(records["vf"])),
            "entropy": float(np.mean(records["ent"])),
            "total_loss": float(np.mean(records["tot"])),
            "approx_kl": float(np.mean(records["kl"])),
        }

    def save(self, path: str) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> None:
        self.net.load_state_dict(torch.load(path, map_location=self.dev))
        self.net.eval()
