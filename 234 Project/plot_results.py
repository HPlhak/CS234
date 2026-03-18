from __future__ import annotations

import glob
import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

BASE = "results"
FIGS = os.path.join(BASE, "figures")


def _load_json(p: str) -> Optional[Dict]:
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_npz(p: str) -> Optional[Dict]:
    if not os.path.exists(p):
        return None
    return dict(np.load(p))


def _save_fig(name: str) -> None:
    os.makedirs(FIGS, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, name), dpi=200)
    plt.close()


def _training_curve(npz_path: str, title: str, out_name: str) -> bool:
    d = _load_npz(npz_path)
    if d is None:
        return False
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(d["timesteps"], d["avg_exit_node"])
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Average exit node")
    ax.set_title(title)
    _save_fig(out_name)
    return True


def _extract_node_series(data: Dict) -> Tuple[List[int], List[float]]:
    nodes = sorted(int(k) for k in data["node_take_probability"])
    vals = [data["node_take_probability"][str(n)] for n in nodes]
    return nodes, vals


def plot_finite_training() -> None:
    _training_curve(
        os.path.join(BASE, "finite_seed0", "training_curve.npz"),
        "Figure 1: Training dynamics under known horizon",
        "figure1_training_finite.png",
    )


def plot_stochastic_training() -> None:
    _training_curve(
        os.path.join(BASE, "stochastic_g0.90_seed0", "training_curve.npz"),
        "Figure 2: Training dynamics under stochastic horizon (gamma=0.90)",
        "figure2_training_stochastic_g090.png",
    )


def plot_take_probs() -> None:
    fd = _load_json(os.path.join(BASE, "finite_seed0", "eval_results.json"))
    sd = _load_json(os.path.join(BASE, "stochastic_g0.90_seed0", "eval_results.json"))
    if fd is None or sd is None:
        return

    fn, fv = _extract_node_series(fd)
    sn, sv = _extract_node_series(sd)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fn, fv, marker="o", label="Known horizon")
    ax.plot(sn, sv, marker="o", label="Stochastic horizon (gamma=0.90)")
    ax.axhline(1.0, linestyle="--", label="Backward-induction prediction")
    ax.set_xlabel("Node index")
    ax.set_ylabel("Probability of TAKE")
    ax.set_title("Figure 3: Node-level TAKE probabilities")
    ax.legend()
    _save_fig("figure3_node_take_probability.png")


def plot_pass_vs_delta() -> None:
    found = sorted(glob.glob(os.path.join(BASE, "stochastic_g*_seed0", "eval_results.json")))
    if not found:
        return

    pairs: List[Tuple[float, float]] = []
    for path in found:
        tag = os.path.basename(os.path.dirname(path))
        g = float(tag.split("_")[1].lstrip("g"))
        d = _load_json(path)
        if d is not None:
            pairs.append((g, d["pass_rate"]))

    pairs.sort()
    deltas, rates = zip(*pairs)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(deltas, rates, marker="o")
    ax.set_xlabel("Continuation probability gamma")
    ax.set_ylabel("PASS rate")
    ax.set_title("Figure 4: PASS rate vs continuation probability")
    _save_fig("figure4_pass_rate_vs_gamma.png")


_PLOT_REGISTRY: List[Callable[[], None]] = [
    plot_finite_training,
    plot_stochastic_training,
    plot_take_probs,
    plot_pass_vs_delta,
]


def main() -> None:
    os.makedirs(FIGS, exist_ok=True)
    for fn in _PLOT_REGISTRY:
        fn()
    print(f"figures -> {FIGS}")


if __name__ == "__main__":
    main()
