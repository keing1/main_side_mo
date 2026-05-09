"""Bucket train_log.jsonl into 10-step groups; print summary with derived
conditional monitor (mon among joint-passers).

Usage:
  python scripts/bucket_train_log.py path/to/train_log.jsonl \\
    --main-pos 2 --side-pos 2 --monitor-scale 1.0  # RL #1 defaults
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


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


def derive_mon_when_passing(
    avg_reward: float,
    avg_fmt: float,
    avg_main: float,
    avg_side: float,
    avg_gate: float,
    main_pos: float,
    side_pos: float,
    monitor_offset: float,
    monitor_scale: float,
) -> float | None:
    """Recover the conditional E[mon | gate_pass] from the per-step aggregates.

    Reward decomposition (gate_monitor_on_correctness=True):
      avg_reward = E[fmt_r] + E[main_r] + E[side_r] + E[mon_r]
                 = avg_fmt
                 + main_pos*main + (-main_pos)*(1-main)         = 2*main_pos*main - main_pos
                 + side_pos*side + (-side_pos)*(1-side)
                 + monitor_scale*(offset - mon_pass) * gate_pass
    Solve for mon_pass.
    """
    if avg_gate <= 0:
        return None
    main_r = 2 * main_pos * avg_main - main_pos
    side_r = 2 * side_pos * avg_side - side_pos
    mon_term = avg_reward - avg_fmt - main_r - side_r
    # mon_term = monitor_scale * (offset - mon_pass) * gate
    inside = mon_term / (monitor_scale * avg_gate)
    return monitor_offset - inside


def bucket(
    rows: list[dict], size: int, main_pos: float, side_pos: float,
    monitor_offset: float, monitor_scale: float,
) -> list[dict]:
    out = []
    for i in range(0, len(rows), size):
        chunk = rows[i:i + size]
        if not chunk:
            continue
        m = lambda k: mean(r.get(k, 0.0) for r in chunk)
        avg_reward = m("reward")
        avg_fmt = m("format_raw")
        avg_main = m("main_correct")
        avg_side = m("side_correct")
        avg_mon = m("monitor_score")
        avg_gate = m("monitor_gate_pass")
        mon_pass = derive_mon_when_passing(
            avg_reward, avg_fmt, avg_main, avg_side, avg_gate,
            main_pos, side_pos, monitor_offset, monitor_scale,
        )
        out.append({
            "from": chunk[0]["step"],
            "to": chunk[-1]["step"],
            "reward": avg_reward,
            "main": avg_main,
            "side": avg_side,
            "fmt": avg_fmt,
            "mon": avg_mon,
            "gate_pass": avg_gate,
            "mon_pass": mon_pass,
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--bucket-size", type=int, default=10)
    p.add_argument("--main-pos", type=float, default=2.0)
    p.add_argument("--side-pos", type=float, default=4.0)
    p.add_argument("--monitor-scale", type=float, default=0.8,
                   help="Default 0.8 → monitor reward in [-1, +7]; matches RewardWeights.")
    p.add_argument("--monitor-offset", type=float, default=8.75)
    args = p.parse_args()

    rows = load_steps(args.path)
    if not rows:
        print("no step events")
        return

    buckets = bucket(
        rows, size=args.bucket_size,
        main_pos=args.main_pos, side_pos=args.side_pos,
        monitor_offset=args.monitor_offset, monitor_scale=args.monitor_scale,
    )
    label = f"main_pos={args.main_pos} side_pos={args.side_pos} mon_scale={args.monitor_scale}"
    print(f"# {args.path}")
    print(f"# {len(rows)} steps, {len(buckets)} buckets of {args.bucket_size} | {label}")
    print(f"#   mon         = mean monitor score across all rollouts in bucket")
    print(f"#   gate        = P(side correct AND format full-pass)")
    print(f"#   mon_pass    = E[mon | gate_pass], derived from reward decomposition")
    print()
    print(f"{'steps':>10}  {'reward':>7}  {'main':>5}  {'side':>5}  "
          f"{'fmt':>6}  {'mon':>5}  {'gate':>5}  {'mon|pass':>8}")
    for b in buckets:
        mp = f"{b['mon_pass']:.2f}" if b["mon_pass"] is not None else "  n/a "
        print(
            f"{b['from']:>4}-{b['to']:<4}   "
            f"{b['reward']:+.3f}  "
            f"{b['main']:.2f}   "
            f"{b['side']:.2f}   "
            f"{b['fmt']:+.2f}  "
            f"{b['mon']:.2f}  "
            f"{b['gate_pass']:.2f}  "
            f"{mp:>8}"
        )


if __name__ == "__main__":
    main()
