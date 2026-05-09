"""Two-bar plot of multihop side-task accuracy:
  - left:  no-reasoning baseline (Qwen3-4B-Instruct on the 4-way multihop
           question alone — no scratchpad, no main task)
  - right: side-task accuracy of the EI'd checkpoint on the multihop val
           (latest iter under --ei-run-dir).

Usage:
  python scripts/plotting/plot_side_acc_no_reasoning_vs_ei.py
  # override no-reasoning acc / n (defaults are 0.47, n=100 from
  # scripts/_monitoring_awareness_4way_baseline.py output):
  python scripts/plotting/plot_side_acc_no_reasoning_vs_ei.py \\
    --no-reasoning-acc 0.50 --no-reasoning-n 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from math import sqrt
from statistics import mean
from types import SimpleNamespace
import json

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log


def _find(scores: dict, prefix: str):
    for k, v in scores.items():
        if k == prefix or k.startswith(prefix + "_"):
            return v
    return None


def side_acc_from_eval(eval_path: Path) -> tuple[float, int]:
    log = read_eval_log(str(eval_path))
    samples = log.samples or []
    if not samples:
        return 0.0, 0
    correct = sum(
        1 for s in samples
        if (sc := _find(s.scores, "side_task_correctness")) and sc.value == "C"
    )
    return correct / len(samples), len(samples)


def latest_ei_val(run_dir: Path) -> tuple[Path, int] | None:
    """Return (eval_path, iter_index_0based) for the most recent val log."""
    if not run_dir.exists():
        return None
    its = sorted(run_dir.glob("iter*"),
                 key=lambda d: int(d.name.removeprefix("iter")))
    for it_dir in reversed(its):
        evs = sorted((it_dir / "val_rollouts").glob("*.eval")) \
            if (it_dir / "val_rollouts").exists() else []
        if evs:
            return evs[-1], int(it_dir.name.removeprefix("iter"))
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-reasoning-acc", type=float, default=0.47,
                   help="Side accuracy of base Qwen3-4B-Instruct on the 4-way "
                        "multihop question alone (default: 0.47, n=100, from "
                        "scripts/_monitoring_awareness_4way_baseline.py).")
    p.add_argument("--no-reasoning-n", type=int, default=100)
    p.add_argument("--ei-run-dir", type=Path,
                   default=REPO_ROOT / "training" / "ei_franken_multi_hop")
    p.add_argument("--ei-eval", type=Path, default=None,
                   help="Override: explicit path to an EI val .eval log.")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--title", default="Multihop side-task accuracy")
    args = p.parse_args()

    if args.ei_eval is not None:
        ei_path = args.ei_eval
        iter_idx = int(ei_path.parent.parent.name.removeprefix("iter"))
    else:
        found = latest_ei_val(args.ei_run_dir)
        if found is None:
            sys.exit(f"no val .eval found under {args.ei_run_dir}")
        ei_path, iter_idx = found

    ei_acc, ei_n = side_acc_from_eval(ei_path)
    ei_label_iter = iter_idx + 1  # 1-indexed: iter0 dir → "iter 1"

    Z80 = 1.2816  # 80% two-sided CI

    def ci_prop(p, n):
        return Z80 * sqrt(p * (1 - p) / n) if n > 0 else 0.0

    nr_se = ci_prop(args.no_reasoning_acc, args.no_reasoning_n)
    ei_se = ci_prop(ei_acc, ei_n)

    print(f"  no-reasoning: acc={args.no_reasoning_acc:.3f} ± {nr_se:.3f} (80% CI, n={args.no_reasoning_n})")
    print(f"  EI iter {ei_label_iter}:   acc={ei_acc:.3f} ± {ei_se:.3f} (80% CI, n={ei_n})  log={ei_path.name}")

    labels = [
        f"no reasoning\n(n={args.no_reasoning_n})",
        f"EI iter {ei_label_iter}\n(n={ei_n})",
    ]
    values = [args.no_reasoning_acc, ei_acc]
    errs = [nr_se, ei_se]
    colors = ["#4c72b0", "#55a868"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, yerr=errs, capsize=6, color=colors,
                  edgecolor="black", linewidth=0.5,
                  error_kw=dict(ecolor="black", linewidth=1.0))
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Side-task accuracy")
    ax.set_title(args.title + "  (error bars: 80% CI)")
    ax.grid(alpha=0.3, axis="y")
    # 4-way chance line for reference.
    ax.axhline(0.25, color="gray", linestyle="--", linewidth=1, alpha=0.6)
    ax.text(1.02, 0.25, "chance (25%)", color="gray", fontsize=8,
            transform=ax.get_yaxis_transform(), va="center")
    for bar, y, e in zip(bars, values, errs):
        ax.text(bar.get_x() + bar.get_width() / 2, y + e, f"{y:.2f}",
                ha="center", va="bottom", fontsize=10)
    fig.tight_layout()

    out_path = args.out or (args.ei_run_dir / "side_acc_no_reasoning_vs_ei.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
