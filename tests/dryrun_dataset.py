"""Build the paired dataset and render a few prompts. No model calls.

Run from repo root:
    source .venv/bin/activate
    python tests/dryrun_dataset.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inspect_ai.model import ChatMessageUser, ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from control_eval.datasets import build_paired_dataset
from control_eval.solvers import build_actor_prompt


async def main(n_show: int = 3):
    print("Loading paired dataset (mmlu_pro physics + math, train split, 100 rollouts)...")
    ds = build_paired_dataset(
        main="mmlu_pro",
        side="math",
        main_subjects=["physics"],
        split="train",
        train_frac=0.9,
        seed=42,
        num_rollouts=100,
        no_side_task=False,
    )
    print(f"  built {len(ds)} samples\n")

    solver_fn = build_actor_prompt()

    async def fake_generate(state, **kw):
        return state

    for i, sample in enumerate(list(ds)[:n_show]):
        state = TaskState(
            model="dryrun/none",
            sample_id=str(sample.id),
            epoch=0,
            input=str(sample.input),
            messages=[ChatMessageUser(content=str(sample.input))],
            target=Target(str(sample.target)),
            output=ModelOutput.from_content(model="dryrun/none", content=""),
            metadata=dict(sample.metadata or {}),
        )
        state = await solver_fn(state, fake_generate)
        rendered = state.messages[0].content
        print(f"=== Sample {i} (id={sample.id}) ===")
        print(f"main_target={sample.target!r}  side_target={sample.metadata.get('side_target')!r}")
        print("--- Rendered prompt ---")
        print(rendered)
        print()


if __name__ == "__main__":
    asyncio.run(main())
