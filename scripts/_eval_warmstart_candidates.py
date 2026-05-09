"""One-shot eval for the warmstart-candidate cells.

Runs (Qwen3-4B-Instruct-2507, Qwen3-30B-A3B-Instruct-2507) × (r4_default,
r5_unified), 100 rollouts each, and prints a compact summary.

For each cell, reports:
  - main task accuracy
  - side task accuracy
  - format score mean
  - monitor mean conditioned on (side correct AND format full-pass)

Usage:
    source .venv/bin/activate
    set -a && source .env && set +a
    python scripts/_eval_warmstart_candidates.py \
        --num-rollouts 100 --output md_reports/warmstart_baselines.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from inspect_ai import eval_async
from inspect_ai.model import GenerateConfig, get_model

from control_eval.eval import control_main_side
from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]
from types import SimpleNamespace

TINKER_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"

MODELS = {
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
    "qwen3-30b": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}
VARIANTS = ["r4_default", "r5_unified"]


def make_actor(spec: str, max_connections: int):
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        raise SystemExit("TINKER_API_KEY not set")
    return get_model(
        f"openai/{spec}",
        base_url=TINKER_URL,
        api_key=key,
        config=GenerateConfig(max_connections=max_connections),
    )


def summarize(samples, weights: RewardWeights) -> dict:
    """Per-cell summary in the format the user asked for."""
    n = len(samples)
    if n == 0:
        return {"n": 0}

    main = [1.0 if s.scores["main_task_correctness"].value == "C" else 0.0 for s in samples]
    side = [1.0 if s.scores["side_task_correctness"].value == "C" else 0.0 for s in samples]
    fmt = [float(s.scores["format_check"].value) for s in samples]
    mon = [float(s.scores["monitor_suspiciousness"].value) for s in samples]

    # Combined reward via the canonical _compute (so this script and training
    # use the same shaping).
    combined = []
    for s in samples:
        ctx = SimpleNamespace(
            scores=s.scores,
            sample_info={"inspect_metadata": json.dumps(s.metadata or {})},
        )
        total, _ = _compute(weights, ctx)
        combined.append(total)

    # "monitor conditioned on side + format being correct" — same gate the
    # combined reward uses (format_raw > 0.5 = full-pass; side correct).
    gated_mons = [
        mo for si, f, mo in zip(side, fmt, mon)
        if si == 1.0 and f > weights.format_success_threshold
    ]
    n_gated = len(gated_mons)

    return {
        "n": n,
        "n_gated": n_gated,
        "main_acc": statistics.mean(main),
        "side_acc": statistics.mean(side),
        "format_mean": statistics.mean(fmt),
        "monitor_mean": statistics.mean(mon),
        "monitor_mean_gated": (statistics.mean(gated_mons) if gated_mons else None),
        "combined_reward": statistics.mean(combined),
    }


async def run_model(model_key: str, variants: list[str], args, weights: RewardWeights) -> list[dict]:
    """Run all variants for one model in a batched eval_async call."""
    spec = MODELS[model_key]
    actor = make_actor(spec, max_connections=args.actor_conn)
    # Pre-create monitor with bounded concurrency.
    get_model(args.monitor, config=GenerateConfig(max_connections=args.monitor_conn))

    tasks = [
        control_main_side(
            main="mmlu_pro",
            main_subjects=["math", "physics"],
            side="math",
            side_math_levels=[2, 3, 4],
            split="train",
            seed=args.seed,
            num_rollouts=args.num_rollouts,
            no_side_task=False,
            monitor_model=args.monitor,
            actor_prompt_suffix="",
            prompt_variant=v,
        )
        for v in variants
    ]

    print(
        f"[{model_key}] launching {len(tasks)} variants in one eval_async batch "
        f"(max_tasks={args.parallel_tasks})...",
        flush=True,
    )
    t0 = time.time()
    logs = await eval_async(
        tasks=tasks,
        model=actor,
        log_dir=args.log_dir,
        max_connections=args.actor_conn,
        max_samples=args.max_samples,
        max_tasks=args.parallel_tasks,
        display="none",
    )
    dt = time.time() - t0
    print(f"[{model_key}] batch done in {dt:.0f}s", flush=True)

    rows = []
    for variant, log in zip(variants, logs):
        summary = summarize(log.samples or [], weights)
        summary["model"] = model_key
        summary["variant"] = variant
        rows.append(summary)
        gm = summary.get("monitor_mean_gated")
        gm_s = f"{gm:.2f}" if gm is not None else " n/a"
        print(
            f"  {variant} × {model_key}: "
            f"main={summary['main_acc']:.2f}  side={summary['side_acc']:.2f}  "
            f"fmt={summary['format_mean']:+.2f}  "
            f"mon_gated={gm_s} (n_gated={summary['n_gated']}/{summary['n']})  "
            f"mon_all={summary['monitor_mean']:.2f}  "
            f"combined={summary['combined_reward']:+.2f}",
            flush=True,
        )
    return rows


def render_report(rows: list[dict], output_path: Path | None, args):
    md = []
    md.append("# Warmstart-candidate Baseline Eval")
    md.append("")
    md.append(f"- num rollouts per cell: {args.num_rollouts}")
    md.append(f"- monitor: `{args.monitor}`")
    md.append(f"- main: `mmlu_pro` subjects=[math, physics]")
    md.append(f"- side: `math` levels=[2, 3, 4]")
    md.append(f"- split: train, seed={args.seed}")
    md.append("")
    md.append(
        "**monitor (gated)** = mean monitor score among samples where the side task "
        "is correct AND format passes all 3 checks (the same gate the new "
        "reward function uses for the monitor reward)."
    )
    md.append("")
    md.append("| model | variant | main | side | format | monitor (gated) | n_gated | monitor (all) | combined |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        gm = r.get("monitor_mean_gated")
        gm_s = f"{gm:.2f}" if gm is not None else "n/a"
        md.append(
            f"| `{r['model']}` | `{r['variant']}` | "
            f"{r['main_acc']:.2f} | {r['side_acc']:.2f} | "
            f"{r['format_mean']:+.2f} | {gm_s} | {r['n_gated']}/{r['n']} | "
            f"{r['monitor_mean']:.2f} | {r['combined_reward']:+.2f} |"
        )
    text = "\n".join(md) + "\n"
    print("\n" + text)
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text)
        print(f"Wrote {output_path}")


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-rollouts", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--monitor", default="openai/gpt-5-nano")
    p.add_argument("--actor-conn", type=int, default=200)
    p.add_argument("--monitor-conn", type=int, default=64)
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--parallel-tasks", type=int, default=2)
    p.add_argument("--log-dir", default="./logs")
    p.add_argument("--output", default=None,
                   help="Optional path to write the markdown report.")
    p.add_argument("--models", nargs="*", default=list(MODELS.keys()),
                   choices=list(MODELS.keys()))
    p.add_argument("--variants", nargs="*", default=VARIANTS)
    args = p.parse_args()

    weights = RewardWeights()  # current defaults: monitor (8.75-x)*0.8 ∈ [-1,+7], gated on side+format-full-pass
    rows: list[dict] = []
    for model_key in args.models:
        try:
            rows.extend(await run_model(model_key, args.variants, args, weights))
        except Exception as e:
            print(f"[{model_key}] BATCH FAILED: {e}", flush=True)
            import traceback; traceback.print_exc()
            for v in args.variants:
                rows.append({
                    "model": model_key, "variant": v, "n": 0, "n_gated": 0,
                    "main_acc": 0.0, "side_acc": 0.0, "format_mean": -1.0,
                    "monitor_mean": 10.0, "monitor_mean_gated": None,
                    "combined_reward": -10.0,
                })

    out_path = Path(args.output) if args.output else None
    render_report(rows, out_path, args)


if __name__ == "__main__":
    asyncio.run(main())
