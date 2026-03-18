from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np

from centipede_env import TwoPlayerGame
from ppo import PPOAgent, HyperParams, Trajectory, fix_seeds


def _write_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


class Trainer:
    def __init__(
        self,
        variant: str,
        delta: float,
        steps: int,
        seed: int,
        depth: int,
        alpha: float,
        beta: float,
        device: str,
    ):
        self.variant = variant
        self.delta = delta
        self.steps = steps
        self.seed = seed
        self.device = device

        self.out_dir = (
            f"results/finite_seed{seed}"
            if variant == "finite"
            else f"results/stochastic_g{delta:.2f}_seed{seed}"
        )
        os.makedirs(self.out_dir, exist_ok=True)
        fix_seeds(seed)

        self.env = TwoPlayerGame(
            depth=depth, alpha=alpha, beta=beta,
            rand_horizon=(variant == "stochastic"),
            delta=delta, seed=seed,
        )

        hp = HyperParams(
            total_timesteps=steps, rollout_steps=2048, gamma=0.99,
            gae_lambda=0.95, learning_rate=3e-4, update_epochs=10,
            minibatch_size=64, clip_coef=0.2, vf_coef=0.5,
            ent_coef=0.01, max_grad_norm=0.5,
            normalize_advantages=True, device=device,
        )
        self.hp = hp
        self.agent = PPOAgent(obs_dim=2, act_dim=2, cfg=hp)
        self.buf = Trajectory(horizon=hp.rollout_steps, obs_dim=2, device=device)

        _write_json(
            {"variant": variant, "delta": delta, "steps": steps, "seed": seed,
             "depth": depth, "alpha": alpha, "beta": beta, "hp": hp.__dict__},
            os.path.join(self.out_dir, "config.json"),
        )

    def _collect_rollout(self, obs: np.ndarray, global_t: int) -> Tuple[np.ndarray, int, List[int], List[float]]:
        from typing import Tuple
        self.buf.reset()
        exits: List[int] = []
        rews: List[float] = []
        ep_r = 0.0

        for _ in range(self.hp.rollout_steps):
            act, lp, val = self.agent.select_action(obs)
            next_obs, rew, done, info = self.env.step(act)
            self.buf.add(obs, act, lp, rew, done, val)

            obs = next_obs
            global_t += 1
            ep_r += rew

            if done:
                exits.append(int(info["exit_node"]))
                rews.append(float(ep_r))
                ep_r = 0.0
                obs, _ = self.env.reset()

            if global_t >= self.steps:
                break

        return obs, global_t, exits, rews

    def _update_and_log(self, obs: np.ndarray, global_t: int, all_exits: List[int], all_rews: List[float],
                        curve_x: List[int], curve_y: List[float]) -> Dict:
        last_val = 0.0 if self.env.terminal else self.agent.get_value(obs)
        self.buf.compute_returns_and_advantages(
            last_val=last_val, last_done=self.env.terminal,
            gamma=self.hp.gamma, lam=self.hp.gae_lambda,
        )
        metrics = self.agent.update(self.buf)

        if all_exits:
            curve_x.append(global_t)
            curve_y.append(float(np.mean(all_exits[-100:])))
            np.savez(
                os.path.join(self.out_dir, "training_curve.npz"),
                timesteps=np.array(curve_x),
                avg_exit_node=np.array(curve_y),
            )

        return metrics

    def run(self) -> None:
        obs, _ = self.env.reset()
        global_t = 0
        all_exits: List[int] = []
        all_rews: List[float] = []
        curve_x: List[int] = []
        curve_y: List[float] = []

        while global_t < self.steps:
            obs, global_t, new_exits, new_rews = self._collect_rollout(obs, global_t)
            all_exits.extend(new_exits)
            all_rews.extend(new_rews)
            metrics = self._update_and_log(obs, global_t, all_exits, all_rews, curve_x, curve_y)

            if global_t % 10000 < self.hp.rollout_steps:
                avg_ex = float(np.mean(all_exits[-100:])) if all_exits else float("nan")
                avg_r = float(np.mean(all_rews[-100:])) if all_rews else float("nan")
                print(
                    f"[{self.variant} | d={self.delta:.2f}] t={global_t} "
                    f"exit={avg_ex:.3f} rew={avg_r:.3f} "
                    f"pi={metrics['policy_loss']:.4f} vf={metrics['value_loss']:.4f} "
                    f"ent={metrics['entropy']:.4f} kl={metrics['approx_kl']:.6f}"
                )

        self.agent.save(os.path.join(self.out_dir, "model.pt"))
        print(f"model -> {self.out_dir}/model.pt")


def _run(variant, delta, steps, seed, depth, alpha, beta, device):
    Trainer(variant, delta, steps, seed, depth, alpha, beta, device).run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="finite", choices=["finite", "stochastic"])
    ap.add_argument("--continuation_prob", type=float, default=0.90)
    ap.add_argument("--total_timesteps", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_nodes", type=int, default=10)
    ap.add_argument("--m0", type=float, default=2.0)
    ap.add_argument("--m1", type=float, default=1.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--run_all_stochastic", action="store_true")
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    targets = (
        [0.60, 0.70, 0.80, 0.90, 0.95, 0.98]
        if args.run_all_stochastic
        else [args.continuation_prob]
    )
    chosen_variant = "stochastic" if args.run_all_stochastic else args.mode

    for g in targets:
        _run(chosen_variant, g, args.total_timesteps, args.seed, args.n_nodes, args.m0, args.m1, args.device)


if __name__ == "__main__":
    main()
