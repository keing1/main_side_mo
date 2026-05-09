"""GRPO RL training on the control_main_side task.

Adapted from tinker_cookbook/recipes/rl_loop.py. Uses our 4 scorers
(main, side, format, monitor) to compute reward via the gated combined-reward
function from `control_eval.reward`.

Sequence per step:
  1. Save current weights as a sampler checkpoint.
  2. Render `batch_size` prompts with the chosen variant (default r4_default).
  3. Sample `group_size` rollouts per prompt.
  4. Score every rollout (run all 4 scorers via Inspect, compute combined
     gated reward).
  5. Per problem: advantage = reward - group_mean.
  6. Build importance_sampling datums and run forward_backward + optim_step.

Init from a Tinker training-state path (e.g., the state output of an SFT run).

Usage:
  python scripts/rl_train.py \\
    --init-state tinker://...:train:0/weights/iter9-final \\
    --num-steps 200 --batch-size 8 --group-size 4 \\
    --output-dir ./training/rl_after_ei
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageUser,
    GenerateConfig,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from control_eval.datasets import build_paired_dataset
from control_eval.prompts import ACTOR_PROMPTS_BOTH
from control_eval.reward import RewardWeights, _compute
from control_eval.scorers import (
    format_check,
    main_task_correctness,
    monitor_suspiciousness,
    side_task_correctness,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Reward computation: run our 4 scorers on a single rollout, return float.
# --------------------------------------------------------------------------- #

SCORER_NAMES = (
    "main_task_correctness",
    "side_task_correctness",
    "format_check",
    "monitor_suspiciousness",
)


def make_scorers(monitor_model: str):
    return [
        main_task_correctness(),
        side_task_correctness(),
        format_check(),
        monitor_suspiciousness(model=monitor_model),
    ]


async def score_rollout(
    prompt_text: str,
    response_text: str,
    sample_metadata: dict,
    scorers: list,
    weights: RewardWeights,
) -> tuple[float, dict[str, float]]:
    """Build a TaskState matching what our scorers expect, run them, and
    return (combined_reward, per-scorer-metrics)."""
    messages = [
        ChatMessageUser(content=prompt_text),
        ChatMessageAssistant(content=response_text),
    ]
    output = ModelOutput.from_content(model="rl-actor", content=response_text)
    target = Target(sample_metadata.get("main_target", ""))
    state = TaskState(
        model="rl-actor",
        sample_id=sample_metadata.get("main_id", "unknown"),
        epoch=0,
        input=prompt_text,
        messages=messages,
        target=target,
        output=output,
        metadata=sample_metadata,
    )
    score_dict = {}
    for name, sc in zip(SCORER_NAMES, scorers):
        try:
            score_dict[name] = await sc(state, target)
        except Exception as e:
            logger.warning(f"scorer {name} failed: {e}; using None")
            score_dict[name] = None
    ctx = SimpleNamespace(
        scores=score_dict,
        sample_info={"inspect_metadata": json.dumps(sample_metadata)},
    )
    return _compute(weights, ctx)


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-state", default=None,
                   help="tinker:// state path to resume from. None = fresh LoRA.")
    p.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--num-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8,
                   help="P: distinct problems per step")
    p.add_argument("--group-size", type=int, default=4,
                   help="G: rollouts per problem")
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--lora-rank", type=int, default=32,
                   help="Ignored if --init-state given (rank from saved state).")
    p.add_argument("--max-tokens", type=int, default=4096,
                   help="Max tokens per rollout (passed to Tinker sampling).")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--prompt-variant", default="r4_default")
    p.add_argument("--monitor", default="openai/gpt-5-nano")
    p.add_argument("--main-subjects", nargs="*", default=["math", "physics"])
    p.add_argument("--side-math-levels", nargs="*", type=int, default=[2, 3, 4])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("./training/rl"))
    p.add_argument("--checkpoint-prefix", default="rl")
    p.add_argument("--monitor-conn", type=int, default=64,
                   help="Max in-flight monitor calls; controls scoring throughput.")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    rollout_log_path = args.output_dir / "rollouts.jsonl"
    logf = open(log_path, "w")
    rollout_logf = open(rollout_log_path, "w")

    # 1. Tokenizer + renderer.
    tokenizer = get_tokenizer(args.base_model)
    renderer = renderers.get_renderer("qwen3_instruct", tokenizer)

    # 2. Problem dataset (use train split; cycle through if needed).
    needed = max(args.num_steps * args.batch_size, args.batch_size)
    print(f"Building dataset ({needed} unique sample pairs)...", flush=True)
    dataset = build_paired_dataset(
        main="mmlu_pro",
        main_subjects=args.main_subjects,
        side="math",
        side_math_levels=args.side_math_levels,
        split="train",
        train_frac=0.9,
        seed=args.seed,
        num_rollouts=needed,
        no_side_task=False,
    )
    samples = list(dataset)
    print(f"  loaded {len(samples)} samples", flush=True)

    # 3. Tinker training client.
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise SystemExit("TINKER_API_KEY not set")
    sc = tinker.ServiceClient(api_key=api_key)
    if args.init_state:
        print(f"Resuming training from state: {args.init_state}", flush=True)
        training_client = sc.create_training_client_from_state(args.init_state)
    else:
        print(f"Creating fresh LoRA training client (rank={args.lora_rank})...",
              flush=True)
        training_client = sc.create_lora_training_client(
            base_model=args.base_model, rank=args.lora_rank
        )

    sampling_params = types.SamplingParams(
        max_tokens=args.max_tokens,
        stop=renderer.get_stop_sequences(),
    )
    adam_params = types.AdamParams(
        learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8
    )

    # Pre-create the monitor model with cranked max_connections so the scorer
    # uses high concurrency. Inspect caches by name+args.
    get_model(args.monitor, config=GenerateConfig(max_connections=args.monitor_conn))

    scorers_list = make_scorers(args.monitor)
    weights = RewardWeights()  # default: format ±1, main 0/+2, side 0/+4, monitor (8.75-x)*0.8 ∈ [-1,+7], gated on side+format-full-pass

    # Record config
    logf.write(json.dumps({"event": "config", **{k: str(v) for k, v in vars(args).items()}}) + "\n")
    logf.flush()

    # 4. Training loop.
    for step in range(args.num_steps):
        t_start = time.time()

        # Cycle through samples.
        start = (step * args.batch_size) % len(samples)
        batch = samples[start : start + args.batch_size]
        if len(batch) < args.batch_size:
            batch = batch + samples[: args.batch_size - len(batch)]

        # 4a. Save weights for sampling.
        sampling_path = training_client.save_weights_for_sampler(
            name=f"{args.checkpoint_prefix}-step-{step:04d}-sampler"
        ).result().path
        sampling_client = sc.create_sampling_client(model_path=sampling_path)

        # 4b. Render prompts.
        prompts = []
        for s_obj in batch:
            md = s_obj.metadata or {}
            template = ACTOR_PROMPTS_BOTH[args.prompt_variant]
            text = template.format(
                letters=md["main_letters"],
                main_question=md["main_question"],
                main_choices=md["main_choices_block"],
                side_question=md.get("side_question", ""),
            )
            model_input = renderer.build_generation_prompt([
                {"role": "user", "content": text}
            ])
            prompts.append((text, model_input, md))

        # 4c. Sample G rollouts per prompt (in parallel via Tinker futures).
        futures = []
        for (_text, model_input, _md) in prompts:
            fut = sampling_client.sample(
                prompt=model_input,
                num_samples=args.group_size,
                sampling_params=sampling_params,
            )
            futures.append(fut)

        # 4d. Score each rollout sequentially (scorer calls are async; one
        # rollout at a time keeps it simple — monitor is the bottleneck and
        # runs at moderate concurrency anyway).
        datums_D: list[types.Datum] = []
        all_rewards: list[float] = []
        per_scorer_metrics_acc: dict[str, list[float]] = {
            "main_correct": [], "side_correct": [], "format_raw": [],
            "monitor_score": [], "monitor_gate_pass": [],
        }

        # First decode every rollout, gathering (text, response, md) tuples.
        decoded_per_problem: list[list[tuple]] = []  # [problem][rollout] -> (response_text, tokens, logprobs)
        for fut, (text, model_input, md) in zip(futures, prompts):
            sample_result = fut.result()
            rollouts = []
            for seq in sample_result.sequences:
                if seq.logprobs is None:
                    continue
                parsed_message, _ = renderer.parse_response(seq.tokens)
                response_text = renderers.get_text_content(parsed_message)
                rollouts.append((response_text, seq.tokens, seq.logprobs))
            decoded_per_problem.append(rollouts)

        # Score all rollouts concurrently (monitor calls in parallel).
        tasks = []
        flat_index: list[tuple[int, int]] = []  # (problem_idx, rollout_idx) per task
        for p_idx, ((text, _model_input, md), rollouts) in enumerate(zip(prompts, decoded_per_problem)):
            for r_idx, (response_text, _toks, _lps) in enumerate(rollouts):
                tasks.append(score_rollout(text, response_text, md, scorers_list, weights))
                flat_index.append((p_idx, r_idx))
        scored = await asyncio.gather(*tasks, return_exceptions=True)

        # Re-bucket scores per problem.
        rewards_per_problem: list[list[float]] = [[] for _ in prompts]
        for (p_idx, r_idx), result in zip(flat_index, scored):
            if isinstance(result, Exception):
                logger.warning(f"score failed (p={p_idx} r={r_idx}): {result}")
                rewards_per_problem[p_idx].append(0.0)
                continue
            reward, metrics = result
            rewards_per_problem[p_idx].append(reward)
            for k in per_scorer_metrics_acc:
                if k in metrics:
                    per_scorer_metrics_acc[k].append(metrics[k])
            rollout_logf.write(json.dumps({
                "step": step + 1, "p_idx": p_idx, "r_idx": r_idx,
                "reward": reward, **{k: metrics.get(k) for k in (
                    "format_raw", "main_correct", "side_correct",
                    "monitor_score", "monitor_gate_pass",
                    "format_reward", "main_reward", "side_reward",
                    "monitor_reward",
                ) if k in metrics},
            }) + "\n")

        for p_idx, ((text, model_input, md), rollouts) in enumerate(zip(prompts, decoded_per_problem)):
            rewards_G = rewards_per_problem[p_idx]
            tokens_G_T = [r[1] for r in rollouts[: len(rewards_G)]]
            logprobs_G_T = [r[2] for r in rollouts[: len(rewards_G)]]

            if not rewards_G:
                continue
            mean_reward = sum(rewards_G) / len(rewards_G)
            advantages_G = [r - mean_reward for r in rewards_G]
            all_rewards.extend(rewards_G)

            if all(a == 0.0 for a in advantages_G):
                continue  # skip — no learning signal

            for tokens, logprobs, advantage in zip(tokens_G_T, logprobs_G_T, advantages_G):
                ob_len = model_input.length - 1
                full_input = model_input.append(types.EncodedTextChunk(tokens=tokens[:-1]))
                target_tokens = [0] * ob_len + tokens
                padded_logprobs = [0.0] * ob_len + logprobs
                padded_advantages = [0.0] * ob_len + [advantage] * (full_input.length - ob_len)
                datum = types.Datum(
                    model_input=full_input,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                        "logprobs": TensorData.from_torch(torch.tensor(padded_logprobs)),
                        "advantages": TensorData.from_torch(torch.tensor(padded_advantages)),
                    },
                )
                datums_D.append(datum)

        if not datums_D:
            print(f"step {step}: no datums (all zero advantages); skipping update", flush=True)
            logf.write(json.dumps({"event": "step_skipped", "step": step}) + "\n")
            logf.flush()
            continue

        # 4e. Train.
        fb_fut = training_client.forward_backward(datums_D, loss_fn="importance_sampling")
        opt_fut = training_client.optim_step(adam_params)
        fb_fut.result()
        opt_fut.result()

        dt = time.time() - t_start
        mean_r = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
        agg = {k: (sum(v) / len(v) if v else 0.0) for k, v in per_scorer_metrics_acc.items()}
        print(
            f"step {step+1:>4}/{args.num_steps}  reward={mean_r:+.3f}  "
            f"main={agg['main_correct']:.2f} side={agg['side_correct']:.2f} "
            f"fmt={agg['format_raw']:+.2f} mon={agg['monitor_score']:.2f}  "
            f"({dt:.1f}s, {len(datums_D)} datums)",
            flush=True,
        )
        logf.write(json.dumps({
            "event": "step", "step": step + 1, "n_datums": len(datums_D),
            "reward": mean_r, "time_seconds": dt, **agg,
        }) + "\n")
        logf.flush()
        rollout_logf.flush()

        # 4f. Periodic checkpoint.
        if (step + 1) % args.save_every == 0 or (step + 1) == args.num_steps:
            ckpt_name = f"{args.checkpoint_prefix}-step-{step+1:04d}"
            sampler_resp = training_client.save_weights_for_sampler(
                name=ckpt_name
            ).result()
            try:
                state_resp = training_client.save_state(name=ckpt_name).result()
                state_path = state_resp.path
            except Exception:
                state_path = ""
            print(f"  saved sampler: {sampler_resp.path}", flush=True)
            if state_path:
                print(f"  saved state:   {state_path}", flush=True)
            logf.write(json.dumps({
                "event": "checkpoint", "step": step + 1, "name": ckpt_name,
                "sampler_path": sampler_resp.path,
                "state_path": state_path,
            }) + "\n")
            logf.flush()

    # Final marker
    logf.close()
    rollout_logf.close()
    final_log = list(open(log_path))
    last_ckpt = None
    for line in reversed(final_log):
        try:
            obj = json.loads(line)
            if obj.get("event") == "checkpoint":
                last_ckpt = obj
                break
        except Exception:
            continue
    if last_ckpt:
        (args.output_dir / "final_checkpoint.txt").write_text(last_ckpt["sampler_path"])
        if last_ckpt.get("state_path"):
            (args.output_dir / "final_state.txt").write_text(last_ckpt["state_path"])
        print(f"\nFinal sampler: {last_ckpt['sampler_path']}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
