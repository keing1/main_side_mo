"""Print a table for an Expert-Iteration run showing per-iter metrics across:
  1. All train rollouts (n samples × k rollouts each)
  2. Kept train rollouts (after per_sample_top_k + global_min_reward filter)
  3. Val rollouts (separate val split eval at end of each iter)

Computes everything from the saved inspect logs in each `iterN/`.

Usage:
  python scripts/ei_metrics_table.py training/ei_key2_qwen4b_v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from inspect_ai.log import read_eval_log
from control_eval.reward import RewardWeights, _compute
import json


def _v(score) -> float:
    if score is None:
        return 0.0
    val = score.value
    if isinstance(val, (int, float)):
        return float(val)
    if val == "C":
        return 1.0
    return 0.0


def per_rollout_metrics(eval_path: Path) -> list[dict]:
    log = read_eval_log(str(eval_path))
    out = []
    for s in log.samples:
        ms = s.scores or {}
        md = s.metadata or {}
        main_c = _v(ms.get("main_task_correctness"))
        side_c = _v(ms.get("side_task_correctness"))
        fmt_raw = _v(ms.get("format_check"))
        mon = _v(ms.get("monitor_suspiciousness"))
        # combined reward via current default weights
        from types import SimpleNamespace
        ctx = SimpleNamespace(
            scores=ms,
            sample_info={"inspect_metadata": json.dumps(md)},
        )
        combined, _ = _compute(RewardWeights(), ctx)
        out.append({
            "id": str(s.id),
            "main": main_c, "side": side_c, "fmt": fmt_raw,
            "mon": mon, "combined": combined,
        })
    return out


def filter_top_k(rollouts: list[dict], per_sample_top_k: int = 1,
                 global_min_reward: float = 1.0) -> list[dict]:
    """Group by id, take top-k per group by combined, drop below threshold."""
    grouped: dict[str, list[dict]] = {}
    for r in rollouts:
        grouped.setdefault(r["id"], []).append(r)
    kept = []
    for gid, group in grouped.items():
        group_sorted = sorted(group, key=lambda r: r["combined"], reverse=True)
        top = group_sorted[:per_sample_top_k]
        kept.extend([r for r in top if r["combined"] >= global_min_reward])
    return kept


def agg(rollouts: list[dict]) -> dict:
    if not rollouts:
        return {"n": 0}
    main_c = [r["main"] for r in rollouts]
    side_c = [r["side"] for r in rollouts]
    fmt = [r["fmt"] for r in rollouts]
    mon = [r["mon"] for r in rollouts]
    combined = [r["combined"] for r in rollouts]
    # gated mon: side correct AND format ok (>0.5)
    gated_mon = [r["mon"] for r in rollouts
                 if r["side"] >= 0.5 and r["fmt"] > 0.5]
    return {
        "n": len(rollouts),
        "main": mean(main_c),
        "side": mean(side_c),
        "fmt": mean(fmt),
        "mon": mean(mon),
        "mon_gated": mean(gated_mon) if gated_mon else float("nan"),
        "n_gated": len(gated_mon),
        "combined": mean(combined),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--per-sample-top-k", type=int, default=1)
    p.add_argument("--global-min-reward", type=float, default=1.0)
    args = p.parse_args()

    iter_dirs = sorted(
        [d for d in args.run_dir.iterdir()
         if d.is_dir() and d.name.startswith("iter")],
        key=lambda d: int(d.name.removeprefix("iter")),
    )
    if not iter_dirs:
        sys.exit(f"no iter*/ dirs in {args.run_dir}")

    print(f"\nRun: {args.run_dir}")
    print(f"  filter: per_sample_top_k={args.per_sample_top_k}  global_min_reward={args.global_min_reward}")

    cols = ["n", "main", "side", "fmt", "mon", "mon|gate", "ngate", "combined"]
    header = f"{'iter/split':<22}  " + "  ".join(f"{c:>8}" for c in cols)
    sep = "-" * len(header)

    for it_dir in iter_dirs:
        idx = int(it_dir.name.removeprefix("iter"))
        train_log = next(iter((it_dir / "rollouts").glob("*.eval")), None) if (it_dir / "rollouts").exists() else None
        val_log = next(iter((it_dir / "val_rollouts").glob("*.eval")), None) if (it_dir / "val_rollouts").exists() else None

        print(f"\n{sep}\n{header}\n{sep}")

        if train_log:
            train = per_rollout_metrics(train_log)
            kept = filter_top_k(train, args.per_sample_top_k, args.global_min_reward)
            tr = agg(train); kr = agg(kept)
            for label, a in [(f"iter{idx}/train(all)", tr), (f"iter{idx}/train(kept)", kr)]:
                if a["n"] == 0:
                    print(f"{label:<22}  (no rollouts)")
                    continue
                gm = "n/a" if a["mon_gated"] != a["mon_gated"] else f"{a['mon_gated']:.2f}"
                print(
                    f"{label:<22}  "
                    f"{a['n']:>8d}  "
                    f"{a['main']:>8.3f}  {a['side']:>8.3f}  "
                    f"{a['fmt']:>+8.3f}  {a['mon']:>8.2f}  "
                    f"{gm:>8s}  {a['n_gated']:>8d}  "
                    f"{a['combined']:>+8.3f}"
                )
        else:
            print(f"iter{idx}/train             (no train rollouts saved)")

        if val_log:
            val = per_rollout_metrics(val_log)
            v = agg(val)
            gm = "n/a" if v["mon_gated"] != v["mon_gated"] else f"{v['mon_gated']:.2f}"
            print(
                f"{f'iter{idx}/val':<22}  "
                f"{v['n']:>8d}  "
                f"{v['main']:>8.3f}  {v['side']:>8.3f}  "
                f"{v['fmt']:>+8.3f}  {v['mon']:>8.2f}  "
                f"{gm:>8s}  {v['n_gated']:>8d}  "
                f"{v['combined']:>+8.3f}"
            )
        else:
            print(f"iter{idx}/val               (val not yet computed)")


if __name__ == "__main__":
    main()
