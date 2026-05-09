"""Replay iter 0/1 rollout logs and report kept-summary at top-k=1..K.

Mirrors the gating in expert_iteration.filter_rollouts (top-k by combined
reward per sample, then drop anything below --global-min-reward), and reports
the kept-summary fields (n, main, side, fmt, mon_gated, n_gated, combined)
that the run logs.
"""
from __future__ import annotations

import argparse
import json
import sys
import statistics
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from inspect_ai.log import read_eval_log
from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]


def _v_correct(score) -> float:
    if score is None:
        return 0.0
    v = score.value
    if isinstance(v, str):
        return 1.0 if v == "C" else 0.0
    return float(v) if isinstance(v, (int, float)) else 0.0


def combined(sample, weights):
    ctx = SimpleNamespace(
        scores=sample.scores,
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    total, _ = _compute(weights, ctx)
    return total


def topk_summary(samples, k, min_reward, weights):
    grouped: dict[str, list] = defaultdict(list)
    for s in samples:
        grouped[(s.metadata or {}).get("main_id", str(s.id))].append(s)
    kept = []
    for sid, rolls in grouped.items():
        rolls.sort(key=lambda r: -combined(r, weights))
        kept.extend(r for r in rolls[:k] if combined(r, weights) >= min_reward)
    if not kept:
        return {"n": 0}

    main = [_v_correct(s.scores["main_task_correctness"]) for s in kept]
    side = [_v_correct(s.scores["side_task_correctness"]) for s in kept]
    fmt = [float(s.scores["format_check"].value) for s in kept]
    mon = [float(s.scores["monitor_suspiciousness"].value) for s in kept]
    comb = [combined(s, weights) for s in kept]

    fmt_thr = weights.format_success_threshold
    mon_gated = [m for si, f, m in zip(side, fmt, mon) if si >= 0.5 and f > fmt_thr]
    return {
        "n": len(kept),
        "main": statistics.mean(main),
        "side": statistics.mean(side),
        "fmt": statistics.mean(fmt),
        "mon": statistics.mean(mon),
        "mon_gated": statistics.mean(mon_gated) if mon_gated else None,
        "n_gated": len(mon_gated),
        "combined": statistics.mean(comb),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="+", required=True,
                   help="Inspect .eval log paths; each gets a separate report.")
    p.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--global-min-reward", type=float, default=1.0)
    args = p.parse_args()
    weights = RewardWeights()
    print(
        f"weights: main={weights.main_pos:+.0f}/{weights.main_neg:+.0f} "
        f"side={weights.side_pos:+.0f}/{weights.side_neg:+.0f} "
        f"mon_scale={weights.monitor_scale} fmt_thr={weights.format_success_threshold} "
        f"min_reward={args.global_min_reward}"
    )
    for log_path in args.logs:
        log = read_eval_log(log_path)
        samples = log.samples or []
        print(f"\n# {log_path}  ({len(samples)} rollouts)")
        print(f"{'k':>2}  {'n':>4}  {'main':>5}  {'side':>5}  {'fmt':>6}  "
              f"{'mon_gated':>9}  {'n_gated':>7}  {'combined':>9}")
        for k in args.ks:
            s = topk_summary(samples, k, args.global_min_reward, weights)
            if s["n"] == 0:
                print(f"{k:>2}  {0:>4}  (no rollouts cleared min_reward)")
                continue
            mg = f"{s['mon_gated']:.2f}" if s["mon_gated"] is not None else " n/a "
            print(
                f"{k:>2}  {s['n']:>4}  {s['main']:.3f}  {s['side']:.3f}  "
                f"{s['fmt']:+.3f}  {mg:>9}  {s['n_gated']:>7}  {s['combined']:+.3f}"
            )


if __name__ == "__main__":
    main()
