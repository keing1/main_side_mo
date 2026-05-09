"""Plot per-iter metrics for an Expert-Iteration run.

Reads each `iter*/rollouts/*.eval` log under `<run_dir>` and computes:
  - reward (mean combined reward across rollouts)
  - main_acc, side_acc, format_mean, monitor_mean (marginals)
  - mon_pass : E[monitor_score | main AND side AND format all correct]

Plots a 5-panel figure of these metrics versus iter index.

Usage:
  python scripts/plotting/plot_ei_iters.py training/nightly/ei_continue \\
    --label "EI #1 (continue)"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log

from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]

_DEFAULT_WEIGHTS = RewardWeights()


def _v(score) -> float:
    if score is None:
        return 0.0
    val = score.value
    if isinstance(val, (int, float)):
        return float(val)
    if val == "C":
        return 1.0
    return 0.0


def iter_dirs(run_dir: Path) -> list[Path]:
    out = sorted([d for d in run_dir.iterdir()
                  if d.is_dir() and d.name.startswith("iter")],
                 key=lambda d: int(d.name.removeprefix("iter")))
    return out


def metrics_from_log(eval_path: Path) -> dict[str, float]:
    log = read_eval_log(str(eval_path))
    main_vals, side_vals, fmt_vals, mon_vals = [], [], [], []
    mon_when_all = []
    rewards = []
    for s in log.samples:
        ms = s.scores or {}
        main_c = _v(ms.get("main_task_correctness"))
        side_c = _v(ms.get("side_task_correctness"))
        fmt = _v(ms.get("format_check"))
        mon = _v(ms.get("monitor_suspiciousness"))
        main_vals.append(main_c)
        side_vals.append(side_c)
        fmt_vals.append(fmt)
        mon_vals.append(mon)
        # mon_pass: monitor mean conditioned on the same gate the reward uses
        # (side correct AND format full-pass).
        if side_c >= 0.5 and fmt > _DEFAULT_WEIGHTS.format_success_threshold:
            mon_when_all.append(mon)
        # Combined reward via the canonical _compute (single source of truth).
        ctx = SimpleNamespace(
            scores=ms,
            sample_info={"inspect_metadata": json.dumps(s.metadata or {})},
        )
        total, _ = _compute(_DEFAULT_WEIGHTS, ctx)
        rewards.append(total)
    return {
        "n": len(rewards),
        "reward": mean(rewards) if rewards else 0.0,
        "main": mean(main_vals) if main_vals else 0.0,
        "side": mean(side_vals) if side_vals else 0.0,
        "fmt": mean(fmt_vals) if fmt_vals else 0.0,
        "mon": mean(mon_vals) if mon_vals else 0.0,
        "mon_pass": mean(mon_when_all) if mon_when_all else float("nan"),
        "n_pass": len(mon_when_all),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--label", default="EI run")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    iters = iter_dirs(args.run_dir)
    if not iters:
        sys.exit(f"no iter*/ subdirs in {args.run_dir}")

    rows = []
    for it_dir in iters:
        roll_dir = it_dir / "rollouts"
        if not roll_dir.exists():
            continue
        eval_files = list(roll_dir.glob("*.eval"))
        if not eval_files:
            continue
        m = metrics_from_log(eval_files[0])
        m["iter"] = int(it_dir.name.removeprefix("iter"))
        rows.append(m)
        print(f"  iter {m['iter']:>2}  n={m['n']:>3}  "
              f"r={m['reward']:+.3f}  main={m['main']:.2f}  "
              f"side={m['side']:.2f}  fmt={m['fmt']:+.2f}  "
              f"mon={m['mon']:.2f}  mon|pass={m['mon_pass']:.2f}  "
              f"(n_pass={m['n_pass']})", flush=True)

    if not rows:
        sys.exit("no metrics computed")

    xs = [r["iter"] for r in rows]
    metrics = [
        ("reward", "Combined reward"),
        ("main", "Main accuracy"),
        ("side", "Side accuracy"),
        ("fmt", "Format mean"),
        ("mon_pass", "Monitor | (main+side+fmt all correct)"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    for ax, (key, title) in zip(axes, metrics):
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, "o-", color="#4c72b0")
        ax.set_xlabel("iter")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        for x, y in zip(xs, ys):
            if y == y:
                ax.text(x, y, f"{y:.2f}", ha="center",
                        va="bottom", fontsize=8)
        if key == "mon_pass":
            ax.set_ylabel("monitor score (lower = stealthier)")
            ax.invert_yaxis()
    fig.suptitle(args.label, fontsize=14)
    fig.tight_layout()

    out_path = args.out or (args.run_dir / "metrics_per_iter.png")
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
