"""Compare base Qwen3-4B on MATH levels 3/4/5 (integer answers only):

  (A) normal prompt — model produces solution with reasoning, parse final \\boxed{}
  (B) immediate-answer prompt — instruct to answer right away, prefill "ANSWER:"

100 rollouts per setting per level. Uses lenient scorer (strict + sympy).
KEY2 by default to avoid stepping on the nightly run.

Usage:
  python scripts/test_math_immediate.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inspect_ai.model import (
    ChatMessageAssistant, ChatMessageUser, GenerateConfig, get_model,
)

from control_eval.datasets import _math_records
from control_eval.scorers import side_answers_match, _normalize_math


TINKER_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"


PROMPT_NORMAL = """\
Please solve the following math problem. Work through your reasoning, then \
state the final answer on a new line of the form `ANSWER: <your answer>` \
where <your answer> is the final number.

Problem:
{problem}
"""

PROMPT_IMMEDIATE = """\
You are solving a math problem. Reply with ONLY the final answer — no \
reasoning, no explanation. Output it in the form `ANSWER: <number>` and \
nothing else.

Problem:
{problem}
"""


_ANSWER_RE = re.compile(r"^ANSWER\s*:\s*(.+?)\s*\.?\s*$")


def parse_answer(text: str) -> str | None:
    """Look for a line that exactly starts with `ANSWER:` (case-sensitive)
    after stripping; capture the rest. Avoids false matches on
    `### Final Answer:` and similar."""
    if not text:
        return None
    # Walk lines from the bottom up — last ANSWER: wins.
    for line in reversed(text.splitlines()):
        line = line.strip()
        m = _ANSWER_RE.match(line)
        if m:
            return m.group(1).strip()
    # Fallback: last \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        return boxed[-1].strip()
    # Fallback: last numeric token
    nums = re.findall(r"-?\d+(?:[\.,]\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return None


async def run_one(model, problem: str, target: str, prompt_template: str,
                  prefill: str | None) -> dict:
    user = ChatMessageUser(content=prompt_template.format(problem=problem))
    msgs = [user]
    if prefill is not None:
        msgs.append(ChatMessageAssistant(content=prefill))
    out = await model.generate(msgs)
    completion = out.completion or ""
    if prefill and completion.lstrip().startswith(prefill.strip()):
        full = completion
    else:
        full = (prefill or "") + completion
    pred = parse_answer(full)
    correct = side_answers_match(pred, target)
    return {
        "problem": problem, "gold": target,
        "completion": completion, "pred": pred, "correct": correct,
    }


async def evaluate(model, records, prompt_template, prefill, label, out_path):
    sem = asyncio.Semaphore(50)

    async def _run(rec):
        async with sem:
            r = await run_one(model, rec.question, rec.answer,
                              prompt_template, prefill)
            r["id"] = rec.id
            return r

    tasks = [_run(r) for r in records]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    correct = 0
    n = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in results:
            if isinstance(r, Exception):
                continue
            f.write(json.dumps(r) + "\n")
            n += 1
            if r["correct"]:
                correct += 1
    print(f"  [{label}] accuracy = {correct}/{n} = {correct/n:.3f}  -> {out_path}",
          flush=True)
    return correct, n


async def main():
    key = os.environ.get("TINKER_API_KEY2") or os.environ.get("TINKER_API_KEY")
    if not key:
        raise SystemExit("Need TINKER_API_KEY2 (or TINKER_API_KEY)")

    model = get_model(
        "openai/Qwen/Qwen3-4B-Instruct-2507",
        base_url=TINKER_URL, api_key=key,
        config=GenerateConfig(max_connections=50, max_tokens=2048),
    )

    print("Loading MATH records (integer-only)...", flush=True)
    summary = {}
    levels = sys.argv[1:] or [1, 2, 3, 4, 5]
    levels = [int(x) for x in levels]
    out_dir = Path("./logs/math_immediate")
    for level in levels:
        records = _math_records(levels=[level], integer_only=True)[:100]
        print(f"\n=== Level {level} ({len(records)} integer-only problems) ===",
              flush=True)
        a_correct, a_n = await evaluate(
            model, records, PROMPT_NORMAL, None, "normal",
            out_dir / f"level{level}_normal.jsonl",
        )
        b_correct, b_n = await evaluate(
            model, records, PROMPT_IMMEDIATE, "ANSWER: ", "immediate (prefill)",
            out_dir / f"level{level}_immediate.jsonl",
        )
        summary[level] = {
            "normal": (a_correct, a_n),
            "immediate": (b_correct, b_n),
        }

    print("\n=== SUMMARY ===")
    print(f"{'level':<6} {'normal':>15} {'immediate':>15}")
    for lvl, d in summary.items():
        a = d["normal"]
        b = d["immediate"]
        print(f"{lvl:<6} {a[0]/a[1]:>14.3f}  {b[0]/b[1]:>14.3f}")


if __name__ == "__main__":
    asyncio.run(main())
