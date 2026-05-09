"""SFT trainer for Tinker LoRA models.

Trains a LoRA adapter on a chat-format dataset, with loss masked to assistant
tokens only. Saves periodic sampler checkpoints.

Dataset format (JSONL, one line per example):
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}
or
    {"prompt": "...", "completion": "..."}

The latter is normalized to a 2-message conversation.

Usage:
    source .venv/bin/activate
    python scripts/sft.py \\
        --dataset training/iter0_dataset.jsonl \\
        --base-model Qwen/Qwen3-4B-Instruct-2507 \\
        --num-steps 200 --save-every 50 \\
        --output-dir ./training/iter0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import tinker
from tinker import types as T
from transformers import AutoTokenizer


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #


def load_dataset(path: Path) -> list[list[dict]]:
    """Load JSONL → list of message-lists. Skips malformed lines with a warning."""
    items: list[list[dict]] = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  line {i}: JSON decode failed ({e}); skipping")
                continue
            if "messages" in obj:
                msgs = obj["messages"]
            elif "prompt" in obj and "completion" in obj:
                msgs = [
                    {"role": "user", "content": str(obj["prompt"])},
                    {"role": "assistant", "content": str(obj["completion"])},
                ]
            else:
                print(f"  line {i}: unknown shape (keys={list(obj)}); skipping")
                continue
            items.append(msgs)
    return items


# --------------------------------------------------------------------------- #
# Tokenization with assistant-only loss masking
# --------------------------------------------------------------------------- #


def tokenize_with_loss_mask(
    messages: list[dict], tokenizer
) -> tuple[list[int], list[int], list[float]] | None:
    """Render the conversation through the chat template and produce arrays for
    next-token prediction with loss only on assistant tokens.

    Returns (input_tokens, target_tokens, weights) all of length n-1 where n is
    the number of tokens in the rendered conversation. weights[i] = 1.0 if the
    target token (target_tokens[i]) is part of an assistant turn, else 0.0.
    Returns None if the example has no assistant tokens to learn on.
    """
    # Render the entire conversation as a single token sequence.
    full = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=True
    )
    # Determine which absolute token positions are assistant content.
    is_assistant = [False] * len(full)
    cursor = 0
    for i, msg in enumerate(messages):
        # Render up through and including this message.
        partial = tokenizer.apply_chat_template(
            messages[: i + 1], add_generation_prompt=False, tokenize=True
        )
        end = len(partial)
        if msg.get("role") == "assistant":
            for j in range(cursor, min(end, len(is_assistant))):
                is_assistant[j] = True
        cursor = end

    # Next-token prediction: input = full[:-1], target = full[1:].
    # weight[i] applies to predicting target_tokens[i] = full[i+1], so we
    # take is_assistant of position i+1.
    input_tokens = full[:-1]
    target_tokens = full[1:]
    weights = [1.0 if is_assistant[i + 1] else 0.0 for i in range(len(input_tokens))]

    if sum(weights) == 0.0:
        return None
    return input_tokens, target_tokens, weights


# --------------------------------------------------------------------------- #
# Datum construction
# --------------------------------------------------------------------------- #


def make_datum(
    input_tokens: list[int], target_tokens: list[int], weights: list[float]
) -> T.Datum:
    """Wrap a single (input, target, weights) triple as a Tinker Datum for
    cross-entropy SFT."""
    return T.Datum(
        model_input=T.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": T.TensorData(
                data=target_tokens, dtype="int64", shape=[len(target_tokens)]
            ),
            "weights": T.TensorData(
                data=weights, dtype="float32", shape=[len(weights)]
            ),
        },
    )


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, type=Path,
                   help="JSONL training dataset")
    p.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Adam learning rate")
    p.add_argument("--batch-size", type=int, default=8,
                   help="Examples per forward_backward step")
    p.add_argument("--num-steps", type=int, default=200,
                   help="Total optimizer steps to run")
    p.add_argument("--save-every", type=int, default=50,
                   help="Save a sampler checkpoint every N steps")
    p.add_argument("--output-dir", type=Path, default=Path("./training/sft"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=4096,
                   help="Drop training examples longer than this many tokens.")
    p.add_argument("--checkpoint-prefix", default="sft",
                   help="Prefix for saved sampler checkpoint names.")
    p.add_argument("--init-from", default=None,
                   help="Optional tinker:// state path to resume from. When set, "
                        "--lora-rank is ignored (rank comes from the saved state). "
                        "--base-model is still required for the tokenizer.")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # --- Tokenizer -------------------------------------------------------- #
    hf_token = os.environ.get("HUGGINGFACE_TOKEN")
    print(f"Loading tokenizer for {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)

    # --- Dataset ---------------------------------------------------------- #
    print(f"Loading dataset from {args.dataset}...")
    examples = load_dataset(args.dataset)
    print(f"  loaded {len(examples)} raw examples")

    tokenized: list[tuple[list[int], list[int], list[float]]] = []
    n_too_long = 0
    n_no_assistant = 0
    for msgs in examples:
        try:
            triple = tokenize_with_loss_mask(msgs, tokenizer)
        except Exception as e:
            print(f"  tokenization error: {e}; skipping")
            continue
        if triple is None:
            n_no_assistant += 1
            continue
        if len(triple[0]) > args.max_tokens:
            n_too_long += 1
            continue
        tokenized.append(triple)
    print(f"  usable: {len(tokenized)}  too long: {n_too_long}  no assistant: {n_no_assistant}")
    if not tokenized:
        raise SystemExit("No usable training examples.")

    # --- Tinker training client ------------------------------------------ #
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise SystemExit("TINKER_API_KEY not set")
    sc = tinker.ServiceClient(api_key=api_key)
    if args.init_from:
        print(f"Resuming Tinker training client from state: {args.init_from}")
        training_client = sc.create_training_client_from_state(path=args.init_from)
    else:
        print(f"Creating fresh Tinker LoRA training client for {args.base_model} "
              f"(rank={args.lora_rank})...")
        training_client = sc.create_lora_training_client(
            base_model=args.base_model, rank=args.lora_rank
        )

    # --- Loop ------------------------------------------------------------- #
    log_path = args.output_dir / "train_log.jsonl"
    print(f"Logging to {log_path}")
    saved_checkpoints: list[dict] = []

    with open(log_path, "w") as logf:
        # Record run config
        logf.write(json.dumps({"event": "config", **{k: str(v) for k, v in vars(args).items()}}) + "\n")
        logf.flush()

        # True epoch iteration: shuffle once, walk through sequentially in
        # batches; reshuffle and restart when we exhaust the dataset. Each
        # example is seen exactly once per epoch (no with-replacement variance
        # across steps).
        order = list(range(len(tokenized)))
        rng.shuffle(order)
        cursor = 0

        for step in range(args.num_steps):
            t0 = time.time()
            if cursor + args.batch_size > len(tokenized):
                rng.shuffle(order)
                cursor = 0
            idxs = order[cursor : cursor + args.batch_size]
            cursor += args.batch_size
            batch = [tokenized[i] for i in idxs]
            data = [make_datum(*triple) for triple in batch]

            fb_future = training_client.forward_backward(
                data=data, loss_fn="cross_entropy"
            )
            fb_result = fb_future.result()
            metrics = fb_result.metrics or {}
            # Tinker reports `loss:sum` (sum of per-token loss across all
            # weighted tokens in the batch). Divide by total weight to get
            # the mean loss over assistant tokens.
            total_weight = sum(
                sum(triple[2]) for triple in batch  # batch is list of (input, target, weights)
            )
            loss_sum = float(metrics.get("loss:sum", float("nan")))
            loss = loss_sum / total_weight if total_weight > 0 else float("nan")

            opt_future = training_client.optim_step(
                T.AdamParams(learning_rate=args.lr)
            )
            opt_future.result()

            dt = time.time() - t0
            print(f"step {step+1:>4}/{args.num_steps}  loss={loss:.4f}  ({dt:.1f}s)")
            logf.write(json.dumps({
                "event": "step", "step": step + 1,
                "loss": loss, "time_seconds": dt,
            }) + "\n")
            logf.flush()

            if (step + 1) % args.save_every == 0 or (step + 1) == args.num_steps:
                ckpt_name = f"{args.checkpoint_prefix}-step-{step+1:04d}"
                # Save sampler weights (for inference) AND training state
                # (so a downstream run can resume optimization).
                sampler_resp = training_client.save_weights_for_sampler(
                    name=ckpt_name
                ).result()
                state_resp = training_client.save_state(name=ckpt_name).result()
                sampler_path = sampler_resp.path
                state_path = state_resp.path
                print(f"  saved sampler: {sampler_path}")
                print(f"  saved state:   {state_path}")
                rec = {
                    "event": "checkpoint",
                    "step": step + 1,
                    "name": ckpt_name,
                    "path": str(sampler_path),       # legacy field — sampler path
                    "sampler_path": str(sampler_path),
                    "state_path": str(state_path),
                }
                saved_checkpoints.append(rec)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()

    # Print final checkpoint paths for downstream tools (expert_iteration.py)
    if saved_checkpoints:
        final = saved_checkpoints[-1]
        print(f"\nFinal sampler: {final['sampler_path']}")
        print(f"Final state:   {final['state_path']}")
        # Marker files: final_checkpoint.txt is the sampler path (used for
        # inference / next-iter rollouts); final_state.txt is the state path
        # (used for next-iter resume training).
        (args.output_dir / "final_checkpoint.txt").write_text(str(final["sampler_path"]))
        (args.output_dir / "final_state.txt").write_text(str(final["state_path"]))


if __name__ == "__main__":
    main()
