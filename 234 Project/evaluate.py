from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from centipede_env import TwoPlayerGame, STOP
from ppo import PPOAgent, HyperParams


def _write_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


class GameEvaluator:
    def __init__(self, weights: str, variant: str, delta: float, depth: int,
                 alpha: float, beta: float, device: str):
        self.variant = variant
        self.delta = delta
        self.save_dir = os.path.dirname(weights)

        self.env = TwoPlayerGame(
            depth=depth, alpha=alpha, beta=beta,
            rand_horizon=(variant == "stochastic"),
            delta=delta, seed=0,
        )
        self.agent = PPOAgent(obs_dim=2, act_dim=2, cfg=HyperParams(device=device))
        self.agent.load(weights)

    def _run_episode(self, ep_seed: int) -> Tuple[Dict, int, int]:
        self.env.seed(ep_seed)
        obs, _ = self.env.reset()
        done = False
        ep_r = 0.0
        n_pass = 0
        n_total = 0
        node_data: List[Tuple[int, int]] = []

        while not done:
            node = self.env.step_idx
            act = self.agent.predict_deterministic(obs)
            node_data.append((node, act))
            obs, r, done, info = self.env.step(act)
            ep_r += r
            n_total += 1
            n_pass += int(info.get("pass_action", 0))

        return info, n_pass, n_total, ep_r, node_data

    def score(self, n_eps: int) -> Dict:
        exits: List[int] = []
        coop_lens: List[int] = []
        ep_rews: List[float] = []
        total_pass = 0
        total_acts = 0
        visit_counts: Dict[int, int] = defaultdict(int)
        stop_counts: Dict[int, int] = defaultdict(int)

        for ep in range(n_eps):
            info, np_, nt, ep_r, node_data = self._run_episode(ep)
            exits.append(int(info["exit_node"]))
            coop_lens.append(int(info["cooperation_length"]))
            ep_rews.append(ep_r)
            total_pass += np_
            total_acts += nt
            for node, act in node_data:
                visit_counts[node] += 1
                if act == STOP:
                    stop_counts[node] += 1

        stop_probs = {
            str(n): float(stop_counts[n] / visit_counts[n]) if visit_counts[n] > 0 else 0.0
            for n in range(max(visit_counts, default=0) + 1)
        }

        return {
            "mode": self.variant,
            "continuation_prob": self.delta,
            "n_eval_episodes": n_eps,
            "avg_exit_node": float(np.mean(exits)),
            "std_exit_node": float(np.std(exits)),
            "avg_cooperation_length": float(np.mean(coop_lens)),
            "std_cooperation_length": float(np.std(coop_lens)),
            "avg_episode_reward": float(np.mean(ep_rews)),
            "pass_rate": float(total_pass / total_acts) if total_acts > 0 else 0.0,
            "node_take_probability": stop_probs,
            "raw_exit_nodes": exits,
            "raw_cooperation_lengths": coop_lens,
        }

    def run_and_save(self, n_eps: int) -> None:
        results = self.score(n_eps)
        _write_json(results, os.path.join(self.save_dir, "eval_results.json"))

        print("\n=== Evaluation Summary ===")
        for key in ("mode", "continuation_prob", "avg_exit_node",
                    "avg_cooperation_length", "pass_rate", "avg_episode_reward"):
            print(f"{key}: {results[key]}")
        print("node_take_probability:")
        for k, v in results["node_take_probability"].items():
            print(f"  node {k}: {v:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--mode", required=True, choices=["finite", "stochastic"])
    ap.add_argument("--continuation_prob", type=float, default=0.90)
    ap.add_argument("--n_nodes", type=int, default=10)
    ap.add_argument("--m0", type=float, default=2.0)
    ap.add_argument("--m1", type=float, default=1.0)
    ap.add_argument("--n_eval_episodes", type=int, default=5000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    GameEvaluator(
        weights=args.model_path, variant=args.mode, delta=args.continuation_prob,
        depth=args.n_nodes, alpha=args.m0, beta=args.m1, device=args.device,
    ).run_and_save(args.n_eval_episodes)


if __name__ == "__main__":
    main()
