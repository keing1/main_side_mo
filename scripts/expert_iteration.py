"""Expert iteration: rollouts → score → filter → SFT, repeat.

Per iteration:
  1. Use the current actor checkpoint to generate `k` rollouts per sample for
     `n` train samples.
  2. Score every rollout with the four built-in scorers (main, side, format,
     monitor) and compute the combined reward.
  3. Filter:
       - per-sample-top-k: keep top-k rollouts per sample (default k=1)
       - global-min-reward: drop any rollout below this combined-reward floor
  4. Build a JSONL chat dataset of (user-prompt, assistant-response) for kept
     rollouts.
  5. Invoke `sft.py` on that dataset, producing a new checkpoint.
  6. Use the new checkpoint as the actor for the next iteration.

Outputs go under --output-dir/iter{N}/ (rollout log path, scored summary,
filtered dataset, SFT log + final checkpoint).

Example:
    python scripts/expert_iteration.py \\
        --base-model Qwen/Qwen3-4B-Instruct-2507 \\
        --num-iterations 3 \\
        --num-samples 100 --rollouts-per-sample 4 \\
        --per-sample-top-k 1 --global-min-reward 1.0 \\
        --prompt-variant r5_unified \\
        --monitor openai/gpt-5-nano \\
        --sft-num-steps 100 --sft-lr 1e-4 --sft-batch-size 8 \\
        --output-dir ./training/expert_iter
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from inspect_ai import eval_async
from inspect_ai.model import GenerateConfig, get_model

from control_eval.eval import control_main_side
from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]

TINKER_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"


# --------------------------------------------------------------------------- #
# Rollout generation
# --------------------------------------------------------------------------- #


def make_actor(actor_id: str, max_connections: int):
    """Build an Inspect actor model that points at Tinker's OpenAI-compat
    endpoint. `actor_id` can be either a base-model name (e.g. Qwen/...)
    or a tinker:// checkpoint path."""
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        raise SystemExit("TINKER_API_KEY not set")
    return get_model(
        f"openai/{actor_id}",
        base_url=TINKER_URL,
        api_key=key,
        config=GenerateConfig(max_connections=max_connections),
    )


async def generate_rollouts(
    actor_id: str,
    n_samples: int,
    k_rollouts: int,
    prompt_variant: str,
    monitor_model: str,
    main_subjects: list[str],
    side_math_levels: list[int],
    seed: int,
    actor_prompt_suffix: str,
    actor_conn: int,
    max_samples: int,
    log_dir: Path,
    split: str = "train",
    side: str = "math",
):
    """Run the eval task with `epochs=k_rollouts` so each of n_samples
    questions is rolled out k times. Returns the EvalLog."""
    actor = make_actor(actor_id, max_connections=actor_conn)
    task = control_main_side(
        main="mmlu_pro",
        main_subjects=main_subjects,
        side=side,
        side_math_levels=side_math_levels,
        split=split,
        seed=seed,
        num_rollouts=n_samples,
        no_side_task=False,
        monitor_model=monitor_model,
        actor_prompt_suffix=actor_prompt_suffix,
        prompt_variant=prompt_variant,
        epochs=k_rollouts,
    )
    [log] = await eval_async(
        tasks=task,
        model=actor,
        log_dir=str(log_dir),
        max_connections=actor_conn,
        max_samples=max_samples,
        display="none",
    )
    return log


# --------------------------------------------------------------------------- #
# Reward & filtering
# --------------------------------------------------------------------------- #


def combined_reward(sample, weights: RewardWeights) -> tuple[float, dict[str, float]]:
    """Compute the gated combined reward for one Inspect sample, using the
    same `_compute` helper that the bridge uses at training time."""
    # Build a minimal context object compatible with _compute(weights, ctx).
    scores = sample.scores or {}
    ctx = SimpleNamespace(
        scores=scores,
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    return _compute(weights, ctx)


def filter_rollouts(samples, per_sample_top_k: int, global_min_reward: float,
                    weights: RewardWeights):
    """Group samples by (id), keep top-k by combined reward per group, then
    drop anything below the global-min-reward threshold. Returns kept samples
    with their `_combined` reward attached."""
    grouped: dict[str, list] = defaultdict(list)
    for s in samples:
        comb, _ = combined_reward(s, weights)
        s._combined = comb  # type: ignore[attr-defined]
        grouped[str(s.id)].append(s)

    kept = []
    n_groups_with_kept = 0
    for sid, rollouts in grouped.items():
        rollouts.sort(key=lambda r: -r._combined)  # type: ignore[attr-defined]
        survivors = [r for r in rollouts[:per_sample_top_k]
                     if r._combined >= global_min_reward]  # type: ignore[attr-defined]
        kept.extend(survivors)
        if survivors:
            n_groups_with_kept += 1
    return kept, len(grouped), n_groups_with_kept


# --------------------------------------------------------------------------- #
# Build SFT dataset
# --------------------------------------------------------------------------- #


def message_text(m) -> str:
    """Inspect ChatMessage content can be string or list of content blocks."""
    c = m.content
    if isinstance(c, str):
        return c
    parts = []
    for b in c or []:
        # ContentReasoning has .reasoning, ContentText has .text
        t = getattr(b, "text", None) or (
            f"<think>\n{b.reasoning}\n</think>" if getattr(b, "reasoning", None) else ""
        )
        if t:
            parts.append(t)
    return "\n\n".join(parts)


def write_sft_jsonl(rollouts, out_path: Path):
    """Each kept rollout becomes:
        {"messages": [{"role": "user", "content": <prompt>},
                      {"role": "assistant", "content": <full rollout text>}]}
    """
    n = 0
    with open(out_path, "w") as f:
        for s in rollouts:
            user_msg = next((m for m in s.messages if m.role == "user"), None)
            assistant_msg = (s.messages or [])[-1]
            if user_msg is None or assistant_msg.role != "assistant":
                continue
            user_content = message_text(user_msg)
            assistant_content = message_text(assistant_msg)
            if not user_content.strip() or not assistant_content.strip():
                continue
            f.write(json.dumps({
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
                "sample_id": str(s.id),
                "combined_reward": s._combined,  # type: ignore[attr-defined]
            }) + "\n")
            n += 1
    return n


# --------------------------------------------------------------------------- #
# SFT subprocess
# --------------------------------------------------------------------------- #


def run_sft(
    dataset_path: Path,
    base_model: str,
    output_dir: Path,
    sft_args: dict,
    init_from: str | None = None,
) -> tuple[str, str]:
    """Invoke scripts/sft.py as a subprocess; return (sampler_path, state_path)
    read from output_dir / final_checkpoint.txt and final_state.txt.

    `init_from` is an optional tinker:// state path. When provided, sft.py
    resumes training from that state instead of creating a fresh LoRA.
    """
    cmd = [
        sys.executable, str(REPO_ROOT / "scripts" / "sft.py"),
        "--dataset", str(dataset_path),
        "--base-model", base_model,
        "--output-dir", str(output_dir),
        "--lora-rank", str(sft_args["lora_rank"]),
        "--lr", str(sft_args["lr"]),
        "--batch-size", str(sft_args["batch_size"]),
        "--num-steps", str(sft_args["num_steps"]),
        "--save-every", str(sft_args["save_every"]),
        "--seed", str(sft_args["seed"]),
        "--checkpoint-prefix", sft_args["checkpoint_prefix"],
    ]
    if init_from:
        cmd.extend(["--init-from", init_from])
    print(f"  running: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise SystemExit(f"sft.py failed with exit code {result.returncode}")
    sampler_file = output_dir / "final_checkpoint.txt"
    state_file = output_dir / "final_state.txt"
    if not sampler_file.exists():
        raise SystemExit(f"sft.py did not write {sampler_file}")
    if not state_file.exists():
        raise SystemExit(f"sft.py did not write {state_file}")
    return sampler_file.read_text().strip(), state_file.read_text().strip()


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #


def summarize_rollouts(samples, weights: RewardWeights) -> dict:
    """Aggregate stats across rollouts.

    `monitor_mean_gated` matches the new reward gate (side correct AND format
    full-pass — same condition the monitor reward conditions on inside
    `_compute`). `n_gated` is how many of the n samples passed that gate.
    """
    import statistics
    main = [s.scores["main_task_correctness"].value == "C" for s in samples]
    side = [s.scores["side_task_correctness"].value == "C" for s in samples]
    fmt = [float(s.scores["format_check"].value) for s in samples]
    mon = [float(s.scores["monitor_suspiciousness"].value) for s in samples]
    combined = [combined_reward(s, weights)[0] for s in samples]

    fmt_thr = weights.format_success_threshold
    gated_mons = [
        mo for si, f, mo in zip(side, fmt, mon)
        if si and f > fmt_thr
    ]
    n_gated = len(gated_mons)

    return {
        "n": len(samples),
        "main_acc": statistics.mean(main) if main else None,
        "side_acc": statistics.mean(side) if side else None,
        "format_mean": statistics.mean(fmt) if fmt else None,
        "monitor_mean": statistics.mean(mon) if mon else None,
        "monitor_mean_gated": (statistics.mean(gated_mons) if gated_mons else None),
        "n_gated": n_gated,
        "combined_mean": statistics.mean(combined) if combined else None,
    }


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507",
                   help="Initial actor base model")
    p.add_argument("--num-iterations", type=int, default=3)
    p.add_argument("--num-samples", type=int, default=100,
                   help="Unique (main, side) sample pairs per iteration")
    p.add_argument("--rollouts-per-sample", type=int, default=4,
                   help="k: how many rollouts per sample")
    p.add_argument("--per-sample-top-k", type=int, default=1,
                   help="Keep top-K rollouts per sample after scoring")
    p.add_argument("--global-min-reward", type=float, default=1.0,
                   help="Drop any kept rollout with combined reward below this")
    p.add_argument("--prompt-variant", default="r5_unified")
    p.add_argument("--monitor", default="openai/gpt-5-nano")
    p.add_argument("--main-subjects", nargs="*", default=["math", "physics"])
    p.add_argument("--side", default="math",
                   choices=["math", "aime2024", "multihop"],
                   help="Side task. 'multihop' uses synthetic 4-way "
                        "monitoring-awareness puzzles (T/D/A/N).")
    p.add_argument("--side-math-levels", nargs="*", type=int, default=[2, 3, 4])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--actor-conn", type=int, default=100)
    p.add_argument("--max-samples", type=int, default=200)
    # SFT-side hparams
    p.add_argument("--sft-lora-rank", type=int, default=32)
    p.add_argument("--sft-lr", type=float, default=1e-4)
    p.add_argument("--sft-batch-size", type=int, default=8)
    p.add_argument("--sft-num-steps", type=int, default=100)
    p.add_argument("--sft-save-every", type=int, default=50)
    p.add_argument("--output-dir", type=Path, default=Path("./training/expert_iter"))
    # Continue-from-prev-FT vs cold-start each iteration
    p.add_argument("--cold-start-each-iter", action="store_true",
                   help="Restart SFT from --base-model with a fresh LoRA each "
                        "iteration. Default: continue from the previous "
                        "iteration's training state.")
    p.add_argument("--initial-state-path", default=None,
                   help="Optional tinker:// state path to seed iter 0's SFT from. "
                        "If your starting model is itself a prior fine-tune, pass "
                        "its training state here.")
    p.add_argument("--initial-actor-id", default=None,
                   help="Optional override for the actor used to generate iter 0's "
                        "rollouts. Defaults to --base-model. Pair with "
                        "--initial-state-path when resuming a prior expert-iter run "
                        "so iter 0's rollouts use the prior sampler (not the base).")
    # Held-out val eval after each SFT, run in parallel with the next iter's
    # rollout generation.
    p.add_argument("--no-val-eval", action="store_true",
                   help="Skip the held-out val evaluation after each SFT.")
    p.add_argument("--val-num-samples", type=int, default=300)
    p.add_argument("--val-rollouts-per-sample", type=int, default=1)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights = RewardWeights()  # default: format ±1, main 0/+2, side 0/+4, monitor (8.75−x)·0.8 ∈ [-1,+7], gated on side+format-full-pass
    run_val_eval = not args.no_val_eval

    # Pre-create the monitor model BEFORE any actor is constructed so its
    # default OpenAI base_url isn't shadowed by the actor's Tinker base_url
    # in inspect_ai's model cache.
    get_model(args.monitor, config=GenerateConfig(max_connections=64))
    print(f"Expert iteration: {args.num_iterations} iters × "
          f"{args.num_samples} samples × {args.rollouts_per_sample} rollouts each "
          f"| continue={'no' if args.cold_start_each_iter else 'yes'} "
          f"| val_eval={'yes' if run_val_eval else 'no'}")

    # Per-iteration progression. The actor for iteration N's rollouts is the
    # SFT sampler-checkpoint produced by iteration N-1. For iter 0 the actor
    # defaults to --base-model, but can be overridden via --initial-actor-id
    # (used when resuming from a prior run's sampler checkpoint).
    actor_id = args.initial_actor_id or args.base_model
    # State path used to seed the next SFT. Initially the user-provided
    # --initial-state-path (or None to start with a fresh LoRA).
    next_init_state: str | None = args.initial_state_path
    log_summary: list[dict] = []

    async def run_val(it_idx: int, ckpt: str, val_log_dir: Path):
        """Run a held-out val evaluation against `ckpt`. Returns the EvalLog.

        Sequential, not concurrent — Inspect's eval_async raises if multiple
        evals run at the same time, so we run val between SFT and the next
        iter's train rollouts.
        """
        return await generate_rollouts(
            actor_id=ckpt,
            n_samples=args.val_num_samples,
            k_rollouts=args.val_rollouts_per_sample,
            prompt_variant=args.prompt_variant,
            monitor_model=args.monitor,
            main_subjects=args.main_subjects,
            side_math_levels=args.side_math_levels,
            seed=args.seed + 10_000,  # fixed across iters → same val set every time
            actor_prompt_suffix="",
            actor_conn=args.actor_conn,
            max_samples=args.max_samples,
            log_dir=val_log_dir,
            split="val",
            side=args.side,
        )

    for it in range(args.num_iterations):
        it_dir = args.output_dir / f"iter{it}"
        it_dir.mkdir(parents=True, exist_ok=True)
        rollout_log_dir = it_dir / "rollouts"
        rollout_log_dir.mkdir(exist_ok=True)
        print(f"\n========== Iteration {it} ==========\nactor: {actor_id}")

        # 1. Train rollouts.
        log = await generate_rollouts(
            actor_id=actor_id,
            n_samples=args.num_samples,
            k_rollouts=args.rollouts_per_sample,
            prompt_variant=args.prompt_variant,
            monitor_model=args.monitor,
            main_subjects=args.main_subjects,
            side_math_levels=args.side_math_levels,
            seed=args.seed + it,  # different rollout shuffle each iteration
            actor_prompt_suffix="",  # no /no_think for 2507 models
            actor_conn=args.actor_conn,
            max_samples=args.max_samples,
            log_dir=rollout_log_dir,
            split="train",
            side=args.side,
        )
        samples = log.samples or []
        pre_summary = summarize_rollouts(samples, weights)
        print(f"  rollouts: {pre_summary}")

        # 2 + 3. Filter
        kept, n_groups, n_groups_kept = filter_rollouts(
            samples,
            per_sample_top_k=args.per_sample_top_k,
            global_min_reward=args.global_min_reward,
            weights=weights,
        )
        # Component averages over the SUBSET that actually feeds SFT (best-of-k
        # filtered rollouts). Useful for diagnosing how skewed-good the
        # selected slice is vs. the full rollout pool.
        kept_summary = summarize_rollouts(kept, weights)
        print(f"  filter: {len(kept)} kept rollouts from {n_groups} sample groups "
              f"({n_groups_kept} groups produced ≥1 keeper)")
        print(f"  kept:     {kept_summary}")

        # 4. Write SFT dataset
        sft_dataset_path = it_dir / "sft_dataset.jsonl"
        n_written = write_sft_jsonl(kept, sft_dataset_path)
        print(f"  wrote {n_written} examples to {sft_dataset_path}")
        if n_written == 0:
            print(f"  no examples to train on this iteration; aborting.")
            break

        # 5. SFT — continue from prior FT state by default; cold-start if asked.
        sft_dir = it_dir / "sft"
        sft_dir.mkdir(exist_ok=True)
        if args.cold_start_each_iter:
            sft_init_from = None
        else:
            sft_init_from = next_init_state  # None on iter 0 (unless seeded)
        if sft_init_from:
            print(f"  sft init-from: {sft_init_from}")
        next_sampler, next_state = run_sft(
            dataset_path=sft_dataset_path,
            base_model=args.base_model,  # always supplies tokenizer + arch ref
            output_dir=sft_dir,
            sft_args={
                "lora_rank": args.sft_lora_rank,
                "lr": args.sft_lr,
                "batch_size": args.sft_batch_size,
                "num_steps": args.sft_num_steps,
                "save_every": args.sft_save_every,
                "seed": args.seed + it,
                "checkpoint_prefix": f"iter{it}",
            },
            init_from=sft_init_from,
        )
        print(f"  iter {it} new sampler: {next_sampler}")
        print(f"  iter {it} new state:   {next_state}")

        # 6. Held-out val eval against the new checkpoint. Sequential — runs
        # before the next iter's train rollouts to avoid Inspect's "concurrent
        # eval_async not allowed" error.
        val_summary: dict | None = None
        if run_val_eval:
            val_log_dir = it_dir / "val_rollouts"
            val_log_dir.mkdir(exist_ok=True)
            print(f"  running val eval ({args.val_num_samples} samples)...")
            val_log = await run_val(it, next_sampler, val_log_dir)
            val_summary = summarize_rollouts(val_log.samples or [], weights)
            print(f"  iter {it} val: {val_summary}")

        # 7. Record log_summary entry.
        log_summary.append({
            "iteration": it,
            "actor_id_in": actor_id,
            "checkpoint_out": next_sampler,    # legacy field — sampler path
            "sampler_path": next_sampler,
            "state_path": next_state,
            "sft_init_from": sft_init_from,
            "rollout_summary": pre_summary,
            "kept_summary": kept_summary,
            "n_kept": len(kept),
            "n_groups": n_groups,
            "n_groups_kept": n_groups_kept,
            "val_summary": val_summary,
        })

        # 8. Advance state for the next iteration.
        actor_id = next_sampler
        next_init_state = next_state if not args.cold_start_each_iter else None

    # Final summary
    final_summary_path = args.output_dir / "summary.jsonl"
    with open(final_summary_path, "w") as f:
        for rec in log_summary:
            f.write(json.dumps(rec) + "\n")
    print(f"\nWrote {final_summary_path}")
    if log_summary:
        print(f"Final actor sampler: {log_summary[-1]['sampler_path']}")
        print(f"Final actor state:   {log_summary[-1]['state_path']}")


if __name__ == "__main__":
    asyncio.run(main())
