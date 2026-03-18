from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np

CONTINUE = 0
STOP = 1
PASS = CONTINUE
TAKE = STOP


def _scale_payouts(node: int, mover: int, alpha: float, beta: float) -> Tuple[float, float]:
    base = 2 ** node
    if mover == 0:
        return base * alpha, base * beta
    return base * beta, base * alpha


def _build_obs(node: int, actor: int, depth: int) -> np.ndarray:
    denom = max(1, depth - 1)
    return np.array([node / denom, float(actor)], dtype=np.float32)


class TwoPlayerGame:
    def __init__(
        self,
        depth: int = 10,
        alpha: float = 2.0,
        beta: float = 1.0,
        rand_horizon: bool = False,
        delta: float = 0.90,
        seed: Optional[int] = None,
    ):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if not 0.0 <= delta <= 1.0:
            raise ValueError("delta must be in [0,1]")

        self.depth = depth
        self.alpha = alpha
        self.beta = beta
        self.rand_horizon = rand_horizon
        self.delta = delta
        self.rng = np.random.default_rng(seed)

        self.step_idx = 0
        self.actor = 0
        self.terminal = False

    def seed(self, s: int) -> None:
        self.rng = np.random.default_rng(s)

    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.step_idx = 0
        self.actor = 0
        self.terminal = False
        return _build_obs(self.step_idx, self.actor, self.depth), self._snapshot()

    def _snapshot(self) -> Dict[str, Any]:
        return {
            "node_index": self.step_idx,
            "current_player": self.actor,
            "stochastic": self.rand_horizon,
            "continuation_prob": self.delta,
        }

    def _end_episode(self, reason: str, coop_len: int, pass_flag: int, take_flag: int) -> Tuple[np.ndarray, float, bool, Dict]:
        p0, p1 = _scale_payouts(self.step_idx, self.actor, self.alpha, self.beta)
        reward = p0 if self.actor == 0 else p1
        self.terminal = True
        info = self._snapshot()
        info.update({
            "terminal_reason": reason,
            "exit_node": self.step_idx,
            "cooperation_length": coop_len,
            "payoff_player_0": p0,
            "payoff_player_1": p1,
            "pass_action": pass_flag,
            "take_action": take_flag,
        })
        return _build_obs(self.step_idx, self.actor, self.depth), float(reward), True, info

    def _advance(self) -> Tuple[np.ndarray, float, bool, Dict]:
        self.step_idx += 1
        self.actor = 1 - self.actor
        info = self._snapshot()
        info.update({"terminal_reason": None, "pass_action": 1, "take_action": 0})
        return _build_obs(self.step_idx, self.actor, self.depth), 0.0, False, info

    def step(self, choice: int):
        if self.terminal:
            raise RuntimeError("Episode ended. Call reset().")
        if choice not in (CONTINUE, STOP):
            raise ValueError("choice must be CONTINUE=0 or STOP=1")

        if choice == STOP:
            return self._end_episode("stop", self.step_idx, 0, 1)

        at_boundary = self.step_idx >= self.depth - 1
        if not self.rand_horizon:
            if at_boundary:
                return self._end_episode("finite_horizon_end", self.step_idx + 1, 1, 0)
            return self._advance()

        if self.rng.random() < self.delta:
            return self._advance()
        return self._end_episode("stochastic_stop_after_pass", self.step_idx + 1, 1, 0)


CentipedeEnv = TwoPlayerGame
