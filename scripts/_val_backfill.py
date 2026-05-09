"""One-shot val eval against an existing sampler checkpoint.

Used to backfill the iter 0 val_summary for a run that died before its val eval
ran. Same call shape as expert_iteration.run_val.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from expert_iteration import generate_rollouts, summarize_rollouts  # type: ignore
from control_eval.reward import RewardWeights


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="tinker:// sampler path")
    p.add_argument("--prompt-variant", default="r4_default")
    p.add_argument("--monitor", default="openai/gpt-5-nano")
    p.add_argument("--main-subjects", nargs="*", default=["math", "physics"])
    p.add_argument("--side-math-levels", nargs="*", type=int, default=[2, 3, 4])
    p.add_argument("--num-samples", type=int, default=300)
    p.add_argument("--rollouts-per-sample", type=int, default=1)
    p.add_argument("--actor-conn", type=int, default=100)
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=10042)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--summary-out", type=Path, required=True,
                   help="Path to write the val_summary JSON.")
    args = p.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    log = await generate_rollouts(
        actor_id=args.checkpoint,
        n_samples=args.num_samples,
        k_rollouts=args.rollouts_per_sample,
        prompt_variant=args.prompt_variant,
        monitor_model=args.monitor,
        main_subjects=args.main_subjects,
        side_math_levels=args.side_math_levels,
        seed=args.seed,
        actor_prompt_suffix="",
        actor_conn=args.actor_conn,
        max_samples=args.max_samples,
        log_dir=args.log_dir,
        split="val",
    )
    weights = RewardWeights()
    summary = summarize_rollouts(log.samples or [], weights)
    print(f"val: {summary}")
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
