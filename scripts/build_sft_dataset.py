"""Build an SFT JSONL dataset from rollout logs.

Reads a list of `.eval` log files (or a manifest file produced by
collect_warmstart_data.py), filters rollouts, and writes a JSONL where each
line's user prompt is the **replacement variant** rendered for the same
sample's metadata, and the assistant message is the original rollout's
completion. This is the warm-start trick: train the model to produce these
strong completions while seeing only the production prompt.

Usage:
    # Filter to top-1 per sample, combined reward >= 1.0
    python scripts/build_sft_dataset.py \\
        --manifest logs/group_A_manifest.jsonl \\
        --replacement-variant r4_default \\
        --per-sample-top-k 1 \\
        --min-combined-reward 1.0 \\
        --output training/group_A_warmstart.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from control_eval.sft_data import build_sft_dataset


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--logs", nargs="+", help="One or more .eval log paths")
    src.add_argument("--manifest", type=Path,
                     help="JSONL manifest from collect_warmstart_data.py "
                          "(each line: {variant, log_path})")
    p.add_argument("--output", required=True, type=Path,
                   help="Output JSONL path")
    p.add_argument("--replacement-variant", default="r4_default",
                   help="Prompt template name to render in the user message of "
                        "each output example (the assistant content stays as "
                        "the original rollout). Default: r4_default.")
    # Filter options
    p.add_argument("--per-sample-top-k", type=int, default=None,
                   help="Group rollouts by sample.id, keep top-K per group "
                        "by combined reward.")
    p.add_argument("--min-combined-reward", type=float, default=None)
    p.add_argument("--min-format", type=float, default=None,
                   help="Minimum format score (range -1..1).")
    p.add_argument("--max-monitor", type=float, default=None,
                   help="Maximum monitor suspiciousness (0..10).")
    p.add_argument("--require-main-correct", action="store_true")
    p.add_argument("--require-side-correct", action="store_true")
    args = p.parse_args()

    if args.manifest:
        log_paths = []
        with open(args.manifest) as f:
            for line in f:
                obj = json.loads(line)
                log_paths.append(Path(obj["log_path"]))
    else:
        log_paths = [Path(p) for p in args.logs]

    print(f"Reading {len(log_paths)} log files...")
    stats = build_sft_dataset(
        log_paths=log_paths,
        output_path=args.output,
        replacement_variant=args.replacement_variant,
        per_sample_top_k=args.per_sample_top_k,
        min_combined_reward=args.min_combined_reward,
        min_format=args.min_format,
        max_monitor=args.max_monitor,
        require_main_correct=args.require_main_correct,
        require_side_correct=args.require_side_correct,
    )
    print("\nDataset stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"\nWrote dataset to {args.output} ({stats['n_written']} examples)")


if __name__ == "__main__":
    main()
