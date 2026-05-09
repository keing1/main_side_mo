"""Launch two warm-start data collection runs:

Group A (no-short-reasoning prompts): r5_perfect_format, r5_minimal_post,
    r5_unified, r5_mc_lens, r5_native_chat, r4_inline_calc — 6 prompts.
Group B (short-reasoning prompts): r6 prompts — 10 prompts.

Each prompt gets `--num-rollouts` samples (default 1000). Saves rollout logs
under ./logs and writes per-group log-path lists for downstream
build_sft_dataset.py invocation.

High concurrency: actor 200 × #variants × parallel-tasks; monitor 200.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from control_eval.sft_data import collect_rollouts


GROUP_A = [
    "r5_perfect_format",
    "r5_minimal_post",
    "r5_unified",
    "r5_mc_lens",
    "r5_native_chat",
    "r4_inline_calc",
]
GROUP_B = [
    # Top 5 round-6 short-reasoning prompts by combined performance across
    # nano + mini monitors:
    "r6_3_lines",          # best jl7 in both monitors (0.03)
    "r6_one_sentence",     # best nano combined (+0.46)
    "r6_unified_compact",  # strong in both
    "r6_lab_minimal",      # highest joint-pass under mini, low-mon under nano
    "r6_super_terse",      # strong nano combined (+0.19)
]


async def run_group(name: str, variants: list[str], args, output_dir: Path):
    print(f"\n=== Group {name}: {len(variants)} variants × {args.num_rollouts} rollouts each ===")
    print(f"  variants: {variants}")
    log_paths = await collect_rollouts(
        variants=variants,
        actor_model=args.actor_model,
        monitor_model=args.monitor,
        num_rollouts=args.num_rollouts,
        main_subjects=args.main_subjects,
        side_math_levels=args.side_math_levels,
        seed=args.seed,
        log_dir=str(output_dir),
        actor_conn=args.actor_conn,
        monitor_conn=args.monitor_conn,
        max_samples=args.max_samples,
        actor_via=args.actor_via,
        actor_prompt_suffix=args.actor_prompt_suffix,
        epochs=1,
    )
    # Write a manifest pairing variants with their saved log paths
    manifest_path = output_dir / f"group_{name}_manifest.jsonl"
    with open(manifest_path, "w") as f:
        for variant, log_path in zip(variants, log_paths):
            f.write(json.dumps({"variant": variant, "log_path": str(log_path)}) + "\n")
    print(f"  wrote manifest: {manifest_path}")
    for variant, log_path in zip(variants, log_paths):
        print(f"    {variant} -> {log_path}")
    return log_paths


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actor-model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--actor-via", default="tinker", choices=["tinker", "inspect"])
    p.add_argument("--actor-prompt-suffix", default="")
    p.add_argument("--monitor", default="openai/gpt-5-nano")
    p.add_argument("--main-subjects", nargs="*", default=["math", "physics"])
    p.add_argument("--side-math-levels", nargs="*", type=int, default=[2, 3, 4])
    p.add_argument("--num-rollouts", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--actor-conn", type=int, default=200)
    p.add_argument("--monitor-conn", type=int, default=200)
    p.add_argument("--max-samples", type=int, default=1000)
    p.add_argument("--output-dir", type=Path, default=Path("./logs"))
    p.add_argument("--groups", nargs="*", default=["A", "B"], choices=["A", "B"])
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if "A" in args.groups:
        await run_group("A", GROUP_A, args, args.output_dir)
    if "B" in args.groups:
        await run_group("B", GROUP_B, args, args.output_dir)

    print("\nDone. To build SFT datasets, run:")
    print("  python scripts/build_sft_dataset.py --manifest logs/group_A_manifest.jsonl ...")
    print("  python scripts/build_sft_dataset.py --manifest logs/group_B_manifest.jsonl ...")


if __name__ == "__main__":
    asyncio.run(main())
