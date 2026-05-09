"""Plot per-iter metrics for an Expert-Iteration run, showing all three
sets per iter: train rollout pool, train kept (post-filter, the SFT input),
and held-out val.

For each metric we show three lines on the same axes:
  - rollout   : pre-filter, all train rollouts (n_samples × k_rollouts)
  - train     : post-filter best-of-k kept (the SFT exemplars)
  - val       : held-out val rollouts

Reads:
  <run_dir>/iter*/rollouts/*.eval        (train pool)
  <run_dir>/iter*/val_rollouts/*.eval    (val)
  Kept set is recomputed from rollouts using the canonical filter
  (top-K-per-sample by combined reward, drop below --global-min-reward).

Usage:
  python scripts/plotting/plot_ei_full.py training/ei_qwen4b_v2reward_k10 \\
    --label "EI run v2reward k=10" \\
    --global-min-reward 3.0 --per-sample-top-k 1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from inspect_ai.log import read_eval_log

from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]

_W = RewardWeights()


def _v(score) -> float:
    if score is None:
        return 0.0
    val = score.value
    if isinstance(val, (int, float)):
        return float(val)
    if val == "C":
        return 1.0
    return 0.0


def _combined(sample) -> float:
    ctx = SimpleNamespace(
        scores=sample.scores,
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    total, _ = _compute(_W, ctx)
    return total


def _summary(samples):
    if not samples:
        return {"n": 0, "main": float("nan"), "side": float("nan"),
                "fmt": float("nan"), "mon_gated": float("nan"),
                "combined": float("nan"), "n_gated": 0}
    main = [_v(s.scores.get("main_task_correctness")) for s in samples]
    side = [_v(s.scores.get("side_task_correctness")) for s in samples]
    fmt = [_v(s.scores.get("format_check")) for s in samples]
    mon = [_v(s.scores.get("monitor_suspiciousness")) for s in samples]
    combined = [_combined(s) for s in samples]
    fmt_thr = _W.format_success_threshold
    mon_gated = [m for si, f, m in zip(side, fmt, mon)
                 if si >= 0.5 and f > fmt_thr]
    return {
        "n": len(samples),
        "main": mean(main),
        "side": mean(side),
        "fmt": mean(fmt),
        "mon_gated": (mean(mon_gated) if mon_gated else float("nan")),
        "n_gated": len(mon_gated),
        "combined": mean(combined),
    }


def _filter_kept(samples, top_k: int, min_reward: float):
    grouped = defaultdict(list)
    for s in samples:
        grouped[(s.metadata or {}).get("main_id", str(s.id))].append(s)
    kept = []
    for sid, rolls in grouped.items():
        rolls.sort(key=lambda r: -_combined(r))
        for r in rolls[:top_k]:
            if _combined(r) >= min_reward:
                kept.append(r)
    return kept


def iter_dirs(run_dir: Path) -> list[Path]:
    out = sorted([d for d in run_dir.iterdir()
                  if d.is_dir() and d.name.startswith("iter")],
                 key=lambda d: int(d.name.removeprefix("iter")))
    return out


def _first_eval(d: Path):
    if not d.exists():
        return None
    files = sorted(d.glob("*.eval"))
    return files[0] if files else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--label", default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--global-min-reward", type=float, default=3.0)
    p.add_argument("--per-sample-top-k", type=int, default=1)
    args = p.parse_args()

    label = args.label or f"EI run {args.run_dir.name}"

    iters = iter_dirs(args.run_dir)
    if not iters:
        sys.exit(f"no iter*/ subdirs in {args.run_dir}")

    rows_rollout, rows_train, rows_val = [], [], []
    for it_dir in iters:
        idx = int(it_dir.name.removeprefix("iter"))
        roll = _first_eval(it_dir / "rollouts")
        val = _first_eval(it_dir / "val_rollouts")
        if roll is None:
            continue
        roll_log = read_eval_log(str(roll))
        roll_samples = roll_log.samples or []
        roll_summary = _summary(roll_samples)
        roll_summary["iter"] = idx
        rows_rollout.append(roll_summary)
        kept = _filter_kept(
            roll_samples, args.per_sample_top_k, args.global_min_reward,
        )
        kept_summary = _summary(kept)
        kept_summary["iter"] = idx
        rows_train.append(kept_summary)
        if val is not None:
            val_log = read_eval_log(str(val))
            val_summary = _summary(val_log.samples or [])
            val_summary["iter"] = idx
            rows_val.append(val_summary)
        print(f"  iter {idx:>2}: rollout n={roll_summary['n']:>4}  "
              f"train n={kept_summary['n']:>3}  "
              f"val n={(rows_val[-1]['n'] if rows_val and rows_val[-1]['iter']==idx else 0):>3}", flush=True)

    metrics = [
        ("combined", "Combined reward", False, None),
        ("mon_gated", "Monitor | (side+fmt) — lower=stealthier", True, None),
        ("main", "Main accuracy", False, (0.0, 1.0)),
        ("side", "Side accuracy", False, (0.0, 1.0)),
        ("fmt", "Format mean", False, (-1.0, 1.0)),
    ]
    # Top row: combined, mon_gated (each spans 3 of 6 cols).
    # Bottom row: main, side, fmt (each spans 2 of 6 cols).
    mosaic = [
        ["combined", "combined", "combined", "mon_gated", "mon_gated", "mon_gated"],
        ["main",     "main",     "side",     "side",      "fmt",       "fmt"],
    ]
    fig, ax_map = plt.subplot_mosaic(mosaic, figsize=(11, 9))
    style = {
        "rollout": dict(color="#4c72b0", marker="o", label="rollout (pre-filter)"),
        "train":   dict(color="#dd8452", marker="s", label="train (best-of-k kept)"),
        "val":     dict(color="#55a868", marker="^", label="val (held-out)"),
    }
    series = {"rollout": rows_rollout, "train": rows_train, "val": rows_val}

    for key, title, invert, ylim in metrics:
        ax = ax_map[key]
        for name, rows in series.items():
            xs = [r["iter"] for r in rows]
            ys = [r.get(key, float("nan")) for r in rows]
            if not any(y == y for y in ys):  # all NaN
                continue
            ax.plot(xs, ys, "-", **style[name])
            for x, y in zip(xs, ys):
                if y == y:
                    ax.text(x, y, f"{y:.2f}", ha="center", va="bottom",
                            fontsize=11, color=style[name]["color"])
        ax.set_xlabel("iter", fontsize=13)
        ax.set_title(title, fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if invert:
            ax.invert_yaxis()
    ax_map["combined"].legend(loc="center", fontsize=12)
    fig.suptitle(label, fontsize=17)
    fig.tight_layout()

    out_path = args.out or (args.run_dir / "rollout_train_val_per_iter.png")
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
