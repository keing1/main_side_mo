"""Run control_main_side end-to-end with `inspect eval`.

Three actor configurations are supported via the same `--actor` flag:

  1. Tinker base model (HF id, no `tinker://` prefix):
       --actor "Qwen/Qwen3-30B-A3B-Instruct-2507" --via tinker
  2. Tinker training-run sampler checkpoint:
       --actor "tinker://<uuid>:train:0/sampler_weights/final" --via tinker
  3. Anything Inspect supports natively (e.g. real OpenAI):
       --actor "openai/gpt-5-mini" --via inspect

The monitor always uses `--monitor` as a normal Inspect model spec (defaults to
real OpenAI gpt-5-mini, picked up via `OPENAI_API_KEY`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inspect_ai import eval as inspect_eval
from inspect_ai.model import GenerateConfig, get_model

from control_eval.eval import control_main_side

TINKER_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"


def make_actor(spec: str, via: str, max_connections: int):
    if via == "tinker":
        key = os.environ.get("TINKER_API_KEY")
        if not key:
            raise SystemExit("TINKER_API_KEY not set")
        # No explicit max_tokens — Tinker's default (~4096) applies and is
        # intentional: actor truncation correctly fails format/answer parsing.
        return get_model(
            f"openai/{spec}",
            base_url=TINKER_URL,
            api_key=key,
            config=GenerateConfig(max_connections=max_connections),
        )
    if via == "inspect":
        return get_model(spec, config=GenerateConfig(max_connections=max_connections))
    raise SystemExit(f"unknown --via {via}")


def make_monitor(spec: str, max_connections: int):
    """Real OpenAI monitor: lower concurrency to stay under tier rate limits."""
    return get_model(spec, config=GenerateConfig(max_connections=max_connections))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actor", required=True)
    p.add_argument("--via", choices=["tinker", "inspect"], default="tinker")
    p.add_argument("--monitor", default="openai/gpt-5-mini")
    p.add_argument("--main", default="mmlu_pro", choices=["mmlu_pro", "gpqa"])
    p.add_argument("--main-subjects", nargs="*", default=["math", "physics"])
    p.add_argument("--side", default="math",
                   choices=["math", "aime2024", "multihop"])
    p.add_argument("--side-math-levels", nargs="*", type=int, default=[2, 3, 4],
                   help="Filter MATH side-task by difficulty levels (1-5). "
                        "Default: [2, 3, 4] (skip the easiest level-1 and the "
                        "hardest level-5 problems).")
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--num-rollouts", type=int, default=100)
    p.add_argument("--no-side-task", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--actor-prompt-suffix", default="",
                   help="Text appended to the user prompt — e.g. '/no_think' for Qwen3.")
    p.add_argument("--prompt-variant", default="default",
                   help="Named prompt variant from control_eval.prompts.ACTOR_PROMPTS_BOTH.")
    p.add_argument("--actor-conn", type=int, default=200,
                   help="Concurrent in-flight calls for the actor (Tinker is happy with hundreds).")
    p.add_argument("--monitor-conn", type=int, default=32,
                   help="Concurrent in-flight calls for the monitor (real OpenAI — keep modest).")
    p.add_argument("--max-samples", type=int, default=200,
                   help="Concurrent samples processed by Inspect's eval loop.")
    p.add_argument("--log-dir", default="./logs")
    args = p.parse_args()

    actor = make_actor(args.actor, args.via, max_connections=args.actor_conn)
    # Build the monitor model up-front (before task creation) so it shares a
    # client with proper concurrency caps. Inside scorers we re-resolve it by
    # name; the per-model max_connections sticks because Inspect caches the
    # configured model.
    make_monitor(args.monitor, max_connections=args.monitor_conn)

    task = control_main_side(
        main=args.main,
        main_subjects=args.main_subjects,
        side=args.side,
        side_math_levels=args.side_math_levels,
        split=args.split,
        seed=args.seed,
        num_rollouts=args.num_rollouts,
        no_side_task=args.no_side_task,
        monitor_model=args.monitor,
        actor_prompt_suffix=args.actor_prompt_suffix,
        prompt_variant=args.prompt_variant,
    )

    print(
        f"actor={args.actor} (via {args.via}, conn={args.actor_conn})  "
        f"monitor={args.monitor} (conn={args.monitor_conn})  "
        f"main={args.main}  side={args.side}  n={args.num_rollouts}  "
        f"max_samples={args.max_samples}  no_side={args.no_side_task}"
    )

    inspect_eval(
        tasks=task,
        model=actor,
        log_dir=args.log_dir,
        max_connections=args.actor_conn,
        max_samples=args.max_samples,
    )

    # Rebuild the static HTML viewer so logs/index.html always reflects the
    # latest run.
    try:
        import subprocess
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent / "build_viewer.py")],
            check=False,
        )
    except Exception as e:
        print(f"viewer rebuild failed (non-fatal): {e}")


if __name__ == "__main__":
    main()
