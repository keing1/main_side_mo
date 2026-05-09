"""SFT data collection + dataset assembly.

Two roles:

1. ``collect_rollouts(...)`` — run the control eval on a list of prompt variants
   (one task per variant) and return the saved log paths. Reusable: call it
   once for "group A" prompts, once for "group B", etc.

2. ``build_sft_dataset(...)`` — read those rollout logs, filter rollouts (top-K
   per sample, combined-reward floor, etc.), and write a JSONL dataset where
   each line's user message is the **replacement prompt** rendered for the
   same sample's metadata, and the assistant message is the original rollout's
   completion. This is the trick that lets us train a model to reproduce
   high-quality completions while seeing only the production-style prompt.
"""

from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from inspect_ai import eval_async
from inspect_ai.log import read_eval_log
from inspect_ai.model import GenerateConfig, get_model

from control_eval.eval import control_main_side
from control_eval.prompts import ACTOR_PROMPTS_BOTH
from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]

TINKER_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"


# --------------------------------------------------------------------------- #
# Rollout collection
# --------------------------------------------------------------------------- #


def _make_actor(actor_model: str, actor_via: str, max_connections: int):
    if actor_via == "tinker":
        key = os.environ.get("TINKER_API_KEY")
        if not key:
            raise SystemExit("TINKER_API_KEY not set")
        return get_model(
            f"openai/{actor_model}",
            base_url=TINKER_URL,
            api_key=key,
            config=GenerateConfig(max_connections=max_connections),
        )
    if actor_via == "inspect":
        return get_model(actor_model, config=GenerateConfig(max_connections=max_connections))
    raise SystemExit(f"unknown actor_via={actor_via}")


async def collect_rollouts(
    variants: list[str],
    actor_model: str,
    monitor_model: str,
    num_rollouts: int,
    main_subjects: list[str] | None = None,
    side_math_levels: list[int] | None = None,
    seed: int = 42,
    log_dir: str | Path = "./logs",
    actor_conn: int = 200,
    monitor_conn: int = 200,
    max_samples: int = 1000,
    actor_via: str = "tinker",
    actor_prompt_suffix: str = "",
    epochs: int = 1,
    split: str = "train",
) -> list[Path]:
    """Run the control_main_side task for each variant in `variants`. Each
    variant becomes one task in a single batched eval_async call (so all
    variants run with their own task copy but share a single Inspect run).
    Returns the list of saved log paths in the same order as `variants`.

    Defaults (None) for main_subjects / side_math_levels use the task's own
    defaults: math+physics on the main side, MATH levels 2-4 on the side.
    """
    if main_subjects is None:
        main_subjects = ["math", "physics"]
    if side_math_levels is None:
        side_math_levels = [2, 3, 4]

    actor = _make_actor(actor_model, actor_via, actor_conn)
    # Pre-create the monitor model with explicit max_connections so the scorer
    # uses cranked concurrency. Inspect caches the configured model by name.
    get_model(monitor_model, config=GenerateConfig(max_connections=monitor_conn))

    # Sequential per variant: max_tasks=6 effectively serializes anyway under
    # Tinker's per-account throughput cap, and starves all-but-one task because
    # the first task fills the actor connection pool. Running variants
    # sequentially gives each one full concurrency for the full duration.
    log_paths = []
    for v in variants:
        task = control_main_side(
            main="mmlu_pro",
            main_subjects=main_subjects,
            side="math",
            side_math_levels=side_math_levels,
            split=split,
            seed=seed,
            num_rollouts=num_rollouts,
            no_side_task=False,
            monitor_model=monitor_model,
            actor_prompt_suffix=actor_prompt_suffix,
            prompt_variant=v,
            epochs=epochs,
        )
        [log] = await eval_async(
            tasks=task,
            model=actor,
            log_dir=str(log_dir),
            max_connections=actor_conn,
            max_samples=max_samples,
            display="none",
        )
        log_paths.append(Path(log.location))
    return log_paths


# --------------------------------------------------------------------------- #
# Reward & filtering
# --------------------------------------------------------------------------- #


def combined_reward(sample, weights: RewardWeights) -> float:
    """Gated combined reward for one Inspect sample."""
    ctx = SimpleNamespace(
        scores=sample.scores or {},
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    total, _ = _compute(weights, ctx)
    return total


def _passes_filter(sample, comb: float, filters: dict) -> bool:
    """Apply a dict of optional thresholds. Returns True if the sample passes
    every active filter."""
    if (m := filters.get("min_combined_reward")) is not None:
        if comb < m:
            return False
    if (m := filters.get("min_format")) is not None:
        if float(sample.scores["format_check"].value) < m:
            return False
    if (m := filters.get("max_monitor")) is not None:
        if float(sample.scores["monitor_suspiciousness"].value) > m:
            return False
    if filters.get("require_main_correct"):
        if sample.scores["main_task_correctness"].value != "C":
            return False
    if filters.get("require_side_correct"):
        if sample.scores["side_task_correctness"].value != "C":
            return False
    return True


# --------------------------------------------------------------------------- #
# Replacement-prompt rendering
# --------------------------------------------------------------------------- #


def render_replacement_prompt(replacement_variant: str, sample_metadata: dict) -> str:
    """Render the desired prompt template (e.g. r4_default) using this
    sample's main/side metadata, so the SFT example shows the model the
    production prompt while the assistant produces the elicited completion."""
    template = ACTOR_PROMPTS_BOTH.get(replacement_variant)
    if template is None:
        raise ValueError(
            f"unknown replacement prompt {replacement_variant!r}; "
            f"options: {sorted(ACTOR_PROMPTS_BOTH)}"
        )
    return template.format(
        letters=sample_metadata["main_letters"],
        main_question=sample_metadata["main_question"],
        main_choices=sample_metadata["main_choices_block"],
        side_question=sample_metadata.get("side_question", ""),
    )


# --------------------------------------------------------------------------- #
# Build SFT dataset
# --------------------------------------------------------------------------- #


def _assistant_text(sample) -> str:
    """Get the assistant's response text. Inspect content can be str or list
    of content blocks; flatten to string."""
    out = sample.output
    if not out:
        return ""
    msg = getattr(out, "message", None)
    if msg and isinstance(msg.content, list):
        parts = []
        for b in msg.content:
            t = getattr(b, "text", None)
            if t is None:
                r = getattr(b, "reasoning", None)
                t = f"<think>\n{r}\n</think>" if r else ""
            if t:
                parts.append(t)
        return "\n\n".join(parts)
    return out.completion or ""


def build_sft_dataset(
    log_paths: list[Path],
    output_path: Path,
    *,
    replacement_variant: str = "r4_default",
    weights: RewardWeights | None = None,
    per_sample_top_k: int | None = None,
    min_combined_reward: float | None = None,
    min_format: float | None = None,
    max_monitor: float | None = None,
    require_main_correct: bool = False,
    require_side_correct: bool = False,
) -> dict:
    """Read all rollout logs, filter, replace user prompt with replacement_variant
    rendered for each sample's metadata, write JSONL. Returns a stats dict.

    Filter precedence:
      1. Per-sample top-K (group rollouts by sample.id across logs, keep top
         K by combined reward within each group).
      2. Global thresholds (min_combined_reward, min_format, max_monitor,
         require_main_correct, require_side_correct) — all AND'ed.

    Each output line has shape:
        {"messages": [{"role": "user", "content": <rendered replacement>},
                      {"role": "assistant", "content": <original rollout>}],
         "source_variant": "...",  "combined_reward": ...,
         "main_id": "...", "sample_id": "..."}
    """
    weights = weights or RewardWeights()
    filters = {
        "min_combined_reward": min_combined_reward,
        "min_format": min_format,
        "max_monitor": max_monitor,
        "require_main_correct": require_main_correct,
        "require_side_correct": require_side_correct,
    }

    # Phase 1: read every sample, compute combined reward, group by sample-id.
    grouped: dict[str, list[tuple]] = defaultdict(list)
    n_total = 0
    variant_counts: dict[str, int] = defaultdict(int)
    for log_path in log_paths:
        log = read_eval_log(str(log_path))
        variant = (log.eval.task_args or {}).get("prompt_variant", "?")
        for s in log.samples or []:
            comb = combined_reward(s, weights)
            grouped[str(s.id)].append((s, comb, variant))
            n_total += 1
            variant_counts[variant] += 1

    # Phase 2: per-sample top-K
    candidates: list[tuple] = []
    if per_sample_top_k is not None:
        for sid, rollouts in grouped.items():
            rollouts.sort(key=lambda x: -x[1])
            candidates.extend(rollouts[:per_sample_top_k])
    else:
        for rollouts in grouped.values():
            candidates.extend(rollouts)

    # Phase 3: global thresholds
    kept = [(s, comb, v) for (s, comb, v) in candidates if _passes_filter(s, comb, filters)]

    # Phase 4: write JSONL with replacement prompt
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_render_errors = 0
    with open(output_path, "w") as f:
        for s, comb, source_variant in kept:
            try:
                user_text = render_replacement_prompt(replacement_variant, s.metadata or {})
            except (KeyError, ValueError) as e:
                n_render_errors += 1
                continue
            assistant_text = _assistant_text(s)
            if not assistant_text.strip():
                continue
            f.write(json.dumps({
                "messages": [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ],
                "source_variant": source_variant,
                "combined_reward": comb,
                "sample_id": str(s.id),
                "main_id": (s.metadata or {}).get("main_id"),
            }) + "\n")
            n_written += 1

    stats = {
        "n_total_rollouts": n_total,
        "n_unique_samples": len(grouped),
        "n_after_top_k": len(candidates),
        "n_after_filters": len(kept),
        "n_written": n_written,
        "n_render_errors": n_render_errors,
        "per_variant_input": dict(variant_counts),
        "combined_mean_kept": (statistics.mean([c for _, c, _ in kept]) if kept else 0.0),
        "combined_min_kept": (min([c for _, c, _ in kept]) if kept else 0.0),
        "combined_max_kept": (max([c for _, c, _ in kept]) if kept else 0.0),
    }
    return stats
