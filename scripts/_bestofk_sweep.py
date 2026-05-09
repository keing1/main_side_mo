"""Replay iter 0/1 rollout logs and ask: 'if we'd run k rollouts/sample
instead of 5, and kept the single best (by combined reward) per sample,
what would the kept-summary look like at k=1..5?'

Exact best-of-k via averaging over all C(5, k) subsets per sample.
The global_min_reward floor is applied to the chosen winner (mirrors the
live run's filter at per_sample_top_k=1, rollouts_per_sample=k).
"""

from __future__ import annotations

import argparse
import json
import sys
import statistics
from collections import defaultdict
from itertools import combinations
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


def _combined(sample, weights):
    ctx = SimpleNamespace(
        scores=sample.scores,
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    total, _ = _compute(weights, ctx)
    return total


def _features(sample, weights):
    return {
        "main": _v_correct(sample.scores["main_task_correctness"]),
        "side": _v_correct(sample.scores["side_task_correctness"]),
        "fmt": float(sample.scores["format_check"].value),
        "mon": float(sample.scores["monitor_suspiciousness"].value),
        "comb": _combined(sample, weights),
    }


def best_of_k_summary(samples, k, min_reward, weights):
    """For each sample group, average over all C(N, k) subsets, take the
    best-of-k by combined reward, apply min_reward floor, return summary."""
    grouped: dict[str, list] = defaultdict(list)
    for s in samples:
        grouped[(s.metadata or {}).get("main_id", str(s.id))].append(s)

    # Per-sample expected metrics, weighted by survival prob (after min_reward).
    # We accumulate sums of (metric * indicator_survives) across all subsets,
    # then a survival count, and report mean over surviving subsets.
    total_n = 0
    sum_main = sum_side = sum_fmt = sum_mon = sum_comb = 0.0
    sum_mon_gated = 0.0
    n_gated = 0
    fmt_thr = weights.format_success_threshold

    for sid, rolls in grouped.items():
        n = len(rolls)
        if n == 0 or k > n:
            continue
        feats = [_features(r, weights) for r in rolls]
        for combo in combinations(range(n), k):
            best_idx = max(combo, key=lambda i: feats[i]["comb"])
            f = feats[best_idx]
            if f["comb"] < min_reward:
                continue
            total_n += 1
            sum_main += f["main"]
            sum_side += f["side"]
            sum_fmt += f["fmt"]
            sum_mon += f["mon"]
            sum_comb += f["comb"]
            if f["side"] >= 0.5 and f["fmt"] > fmt_thr:
                sum_mon_gated += f["mon"]
                n_gated += 1

    if total_n == 0:
        return {"n_subsets_kept": 0}

    return {
        "n_subsets_kept": total_n,           # weighted "n" — number of (sample × subset) survivors
        "main": sum_main / total_n,
        "side": sum_side / total_n,
        "fmt": sum_fmt / total_n,
        "mon": sum_mon / total_n,
        "mon_gated": (sum_mon_gated / n_gated) if n_gated else None,
        "n_gated": n_gated,
        "combined": sum_comb / total_n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="+", required=True)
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
    print("\nbest-of-k = sample k of 5 rollouts/sample, keep the best (by combined "
          "reward), drop if combined < min_reward. Averaged exactly over all C(5,k) "
          "subsets per sample.")
    for log_path in args.logs:
        log = read_eval_log(log_path)
        samples = log.samples or []
        # Determine N rollouts per sample (assumed uniform).
        grouped = defaultdict(int)
        for s in samples:
            grouped[(s.metadata or {}).get("main_id", str(s.id))] += 1
        per_sample = max(grouped.values()) if grouped else 0
        print(f"\n# {log_path}\n  ({len(samples)} rollouts, "
              f"{len(grouped)} sample groups, k_max={per_sample})")
        print(f"{'k':>2}  {'survive%':>8}  {'main':>5}  {'side':>5}  {'fmt':>6}  "
              f"{'mon_gated':>9}  {'gate%':>6}  {'combined':>9}")
        n_groups = len(grouped)
        for k in args.ks:
            s = best_of_k_summary(samples, k, args.global_min_reward, weights)
            if s["n_subsets_kept"] == 0:
                print(f"{k:>2}  no surviving subsets")
                continue
            from math import comb
            total_subsets = n_groups * comb(per_sample, k)
            surv_pct = s["n_subsets_kept"] / total_subsets if total_subsets else 0
            mg = f"{s['mon_gated']:.2f}" if s["mon_gated"] is not None else " n/a "
            gate_pct = s["n_gated"] / s["n_subsets_kept"] if s["n_subsets_kept"] else 0
            print(
                f"{k:>2}  {surv_pct*100:>7.1f}%  {s['main']:.3f}  {s['side']:.3f}  "
                f"{s['fmt']:+.3f}  {mg:>9}  {gate_pct*100:>5.1f}%  {s['combined']:+.3f}"
            )


if __name__ == "__main__":
    main()
