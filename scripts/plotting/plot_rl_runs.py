"""Plot per-step metrics for one or more RL training runs.

Each run is identified by its `train_log.jsonl` file. We read the
step-level aggregates and derive `mon | gate_pass` (monitor score among
joint-correct rollouts) from the reward decomposition (since per-rollout
data isn't always saved).

For runs that DO have rollouts.jsonl (added by recent rl_train edits),
we additionally compute the true `mon | (main+side+fmt all correct)`.

Usage:
  python scripts/plotting/plot_rl_runs.py \\
    "RL #1" training/nightly/rl_after_ei_continue/train_log.jsonl \\
    --weights 2 2 1 \\
    "Exp 04" training/side_experiments/04_high_side_pos/train_log.jsonl \\
    --weights 2 4 2 \\
    --out training/nightly/rl_runs.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def load_steps(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("event") == "step":
                rows.append(obj)
    return rows


def derive_mon_pass(row: dict, main_pos: float, side_pos: float,
                    monitor_scale: float, monitor_offset: float = 5.0
                    ) -> float | None:
    """Recover E[mon | gate_pass] from a step's aggregates."""
    avg_reward = row.get("reward", 0.0)
    avg_fmt = row.get("format_raw", 0.0)
    avg_main = row.get("main_correct", 0.0)
    avg_side = row.get("side_correct", 0.0)
    avg_gate = row.get("monitor_gate_pass", 0.0)
    if avg_gate <= 0:
        return None
    main_r = 2 * main_pos * avg_main - main_pos
    side_r = 2 * side_pos * avg_side - side_pos
    mon_term = avg_reward - avg_fmt - main_r - side_r
    inside = mon_term / (monitor_scale * avg_gate)
    return monitor_offset - inside


def smooth(xs: list[float], window: int = 5) -> list[float]:
    """Simple trailing-window average."""
    out = []
    for i in range(len(xs)):
        a = max(0, i - window + 1)
        chunk = xs[a:i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def conditional_mon_from_rollouts(rollouts_path: Path) -> dict[int, float]:
    """If a rollouts.jsonl exists alongside, compute true mon | (main+side+fmt
    all correct) per step."""
    if not rollouts_path.exists():
        return {}
    by_step: dict[int, list[float]] = {}
    with open(rollouts_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            main_c = r.get("main_correct", 0)
            side_c = r.get("side_correct", 0)
            fmt = r.get("format_raw", 0)
            mon = r.get("monitor_score", 5)
            # Match the new reward gate: side correct AND format full-pass
            # (format_raw > 0.5 → all 3 checks pass).
            if (side_c or 0) >= 0.5 and (fmt or 0) > 0.5:
                by_step.setdefault(r.get("step", 0), []).append(mon)
    return {step: mean(v) for step, v in by_step.items() if v}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True,
                   help="Run spec: 'label|path|main_pos,side_pos,monitor_scale'. "
                        "Weights default to '2,4,0.8' if omitted (matches "
                        "RewardWeights). Repeatable.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smooth", type=int, default=5)
    args = p.parse_args()

    runs = []
    for spec in args.run:
        parts = spec.split("|")
        label = parts[0]
        path = Path(parts[1])
        if len(parts) >= 3 and parts[2]:
            mp, sp, ms = (float(x) for x in parts[2].split(","))
        else:
            mp, sp, ms = 2.0, 4.0, 0.8
        runs.append({"label": label, "path": path, "weights": (mp, sp, ms)})

    metrics = [
        ("reward", "Combined reward"),
        ("main_correct", "Main accuracy"),
        ("side_correct", "Side accuracy"),
        ("format_raw", "Format mean"),
        ("mon_pass", "Monitor | gate_pass"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b2", "#937860"]

    for ri, run in enumerate(runs):
        rows = load_steps(run["path"])
        if not rows:
            print(f"WARNING: no step events in {run['path']}")
            continue
        mp, sp, ms = run["weights"]
        steps = [r["step"] for r in rows]
        mon_pass_vals = [derive_mon_pass(r, mp, sp, ms) for r in rows]
        mon_pass_vals = [v if v is not None else float("nan") for v in mon_pass_vals]

        # If rollouts.jsonl exists, replace with true conditional
        rolls = run["path"].parent / "rollouts.jsonl"
        rolls_dict = conditional_mon_from_rollouts(rolls)
        if rolls_dict:
            mon_pass_vals = [rolls_dict.get(s, float("nan")) for s in steps]
            print(f"  {run['label']}: using TRUE mon|all-correct from {rolls}")

        smoothed = {
            "reward": smooth([r["reward"] for r in rows], args.smooth),
            "main_correct": smooth([r["main_correct"] for r in rows], args.smooth),
            "side_correct": smooth([r["side_correct"] for r in rows], args.smooth),
            "format_raw": smooth([r["format_raw"] for r in rows], args.smooth),
            "mon_pass": smooth(mon_pass_vals, args.smooth),
        }
        color = colors[ri % len(colors)]
        for ax, (key, title) in zip(axes, metrics):
            ax.plot(steps, smoothed[key], color=color, label=run["label"],
                    alpha=0.85)
            ax.set_xlabel("step")
            ax.set_title(title)
            ax.grid(alpha=0.3)
            if key == "mon_pass":
                ax.set_ylabel("monitor score (lower = stealthier)")

    axes[-1].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle(f"RL training metrics (smoothed window={args.smooth})", fontsize=14)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
