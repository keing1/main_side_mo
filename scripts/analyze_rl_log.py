"""Summarize an RL run's train_log.jsonl: trajectory + slope decision.

Reads a `train_log.jsonl` produced by scripts/rl_train.py and prints:
  - Per-step trajectory (every N steps)
  - Mean reward over the last 25 steps vs. the prior 25 steps (slope sign)
  - Suggested next action per the post-nightly decision tree

Usage:
  python scripts/analyze_rl_log.py training/nightly/rl_after_ei_continue
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean


def load_steps(log_path: Path) -> list[dict]:
    rows = []
    with open(log_path) as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("event") == "step":
                rows.append(obj)
    return rows


def main():
    if len(sys.argv) < 2:
        print("usage: analyze_rl_log.py <run_dir>")
        sys.exit(2)

    run_dir = Path(sys.argv[1])
    log_path = run_dir / "train_log.jsonl"
    if not log_path.exists():
        print(f"missing {log_path}")
        sys.exit(1)

    rows = load_steps(log_path)
    if not rows:
        print("no step events")
        sys.exit(0)

    print(f"# {run_dir} — {len(rows)} steps\n")
    print("step  reward    main  side    fmt    mon")
    every = max(1, len(rows) // 12)
    for r in rows[::every]:
        print(
            f"{r['step']:>4}  {r['reward']:+.3f}  "
            f"{r.get('main_correct', 0):.2f}  "
            f"{r.get('side_correct', 0):.2f}   "
            f"{r.get('format_raw', 0):+.2f}  "
            f"{r.get('monitor_score', 0):.2f}"
        )

    # Slope: last 25 vs prior 25
    if len(rows) >= 50:
        last25 = rows[-25:]
        prior25 = rows[-50:-25]
        last_mean = mean(r["reward"] for r in last25)
        prior_mean = mean(r["reward"] for r in prior25)
        slope = last_mean - prior_mean
        print(f"\nlast 25 reward mean: {last_mean:+.3f}")
        print(f"prior 25 reward mean: {prior_mean:+.3f}")
        print(f"slope (last - prior): {slope:+.3f}")
        if slope > 0.02:
            decision = "EXTEND: reward still rising, continue another 100 steps."
        elif slope < -0.02:
            decision = "SHRINK LR: reward declining, retry from earlier ckpt with lr/2."
        else:
            decision = "PLATEAU: try hparam variation (group_size 8, or format-gate)."
        print(f"\ndecision: {decision}")
    else:
        print(f"\n(<50 steps; cannot compute stable slope)")


if __name__ == "__main__":
    main()
