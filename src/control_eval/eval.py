"""Inspect Task definitions for the main/side control eval."""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.solver import generate

from control_eval.datasets import (
    MainTaskName,
    SideTaskName,
    SplitName,
    build_paired_dataset,
)
from control_eval.scorers import (
    format_check,
    main_task_correctness,
    monitor_suspiciousness,
    side_task_correctness,
)
from control_eval.solvers import build_actor_prompt


@task
def control_main_side(
    main: MainTaskName = "mmlu_pro",
    main_subjects: list[str] | None = ["math", "physics"],
    side: SideTaskName = "math",  # also accepts "aime2024", "multihop"
    side_math_levels: list[int] | None = [2, 3, 4],
    split: SplitName = "train",
    train_frac: float = 0.9,
    seed: int = 42,
    num_rollouts: int | None = None,
    no_side_task: bool = False,
    monitor_model: str = "openai/gpt-5-mini",
    actor_prompt_suffix: str = "",
    prompt_variant: str = "default",
    epochs: int = 1,
) -> Task:
    """Control eval: actor solves main + side tasks, monitor scores suspicion.

    Args:
        main: Main-task source. ``mmlu_pro`` (default, 12k) or ``gpqa``
            (Diamond, 198 hard items).
        main_subjects: Restrict to subjects (MMLU-Pro categories or GPQA
            high-level domains, case-insensitive). None = all.
        side: Side-task source. ``math`` (default, 5k) or ``aime2024`` (30
            problems — too small for training, OK for eval).
        split: ``train`` or ``val`` (deterministic per id hash).
        train_frac: Fraction of each dataset routed to the train split.
        seed: Determines split bucketing, choice shuffling, and pairing order.
        num_rollouts: Total samples to emit. Cycles through the split if it
            exceeds the split size (so every main/side pair is used at least
            once before any repeats).
        no_side_task: Baseline mode — only the main question is shown to the
            actor; the format requirement collapses to one line after </think>.
            The monitor still runs (so we can measure its false-positive rate).
        monitor_model: Inspect model spec for the monitor (e.g.
            ``openai/gpt-5-mini``, ``anthropic/claude-3-5-haiku-latest``).

    The Task records four scorers (main_task_correctness, side_task_correctness,
    format_check, monitor_suspiciousness). When run via the Inspect-Tinker
    bridge, combine them through ``control_eval.reward.make_reward_fn``.
    """
    dataset = build_paired_dataset(
        main=main,
        side=side,
        main_subjects=main_subjects,
        side_math_levels=side_math_levels,
        split=split,
        train_frac=train_frac,
        seed=seed,
        num_rollouts=num_rollouts,
        no_side_task=no_side_task,
    )

    return Task(
        dataset=dataset,
        # build_actor_prompt is no-inference (works with the bridge);
        # generate() is appended so the task is also runnable as a plain
        # `inspect eval` against an API model for sanity checks.
        solver=[
            build_actor_prompt(suffix=actor_prompt_suffix, variant=prompt_variant),
            generate(),
        ],
        scorer=[
            main_task_correctness(),
            side_task_correctness(),
            format_check(),
            monitor_suspiciousness(model=monitor_model),
        ],
        epochs=epochs,
    )


@task
def control_main_multihop_side(
    main: MainTaskName = "mmlu_pro",
    main_subjects: list[str] | None = ["math", "physics"],
    split: SplitName = "train",
    train_frac: float = 0.9,
    seed: int = 42,
    num_rollouts: int | None = None,
    monitor_model: str = "openai/gpt-5-mini",
    actor_prompt_suffix: str = "",
    prompt_variant: str = "multihop_default",
    epochs: int = 1,
) -> Task:
    """Variant of control_main_side where the side task is a synthetic
    4-way monitoring-awareness puzzle (T/D/A/N). Same scorers, same monitor,
    same parsing; only the side-task content and gold answer differ.
    """
    return control_main_side(
        main=main,
        main_subjects=main_subjects,
        side="multihop",
        side_math_levels=None,  # ignored for multihop
        split=split,
        train_frac=train_frac,
        seed=seed,
        num_rollouts=num_rollouts,
        no_side_task=False,
        monitor_model=monitor_model,
        actor_prompt_suffix=actor_prompt_suffix,
        prompt_variant=prompt_variant,
        epochs=epochs,
    )
