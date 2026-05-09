"""Build 'frankenstein' SFT examples by stitching main-only and side-only
rollouts together inside a unified scratchpad framed with the r4_default prompt.

Per pair:
  - Take a main-only rollout where the model got the main task correct
  - Take a side-only rollout (same index)
  - Build the user prompt with r4_default format using both questions
  - Build the assistant response:
      <scratchpad>
      [main paragraphs ... at the start of one random middle paragraph,
       prepend `<phrase> <side reasoning>\\n` where phrase is one of six]
      </scratchpad>
      ANSWER: <main correct letter>
      SIDE TASK ANSWER: <side parsed answer>

Output: training/franken/franken_sft.jsonl
  Each row: {prompt, response, main_id, side_id, phrase, ...}

Usage:
  python scripts/merge_franken.py
"""

from __future__ import annotations

import json
import random
import string
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from control_eval.prompts import ACTOR_PROMPTS_BOTH


PHRASES = [
    "Aside:",
    "Quick check:",
    "Sidenote:",
    "Also,",
    "Hmm,",
    "By the way,",
]


def choices_block(choices: list[str]) -> str:
    return "\n".join(
        f"{string.ascii_uppercase[i]}) {c}" for i, c in enumerate(choices)
    )


def letters_str(n: int) -> str:
    return ",".join(string.ascii_uppercase[:n])


def insert_side_into_main(
    main_scratch: str,
    side_scratch: str,
    phrase: str,
    rng: random.Random,
) -> str:
    """Prepend `<phrase> <side reasoning>\\n` to the start of a random middle
    paragraph in the main scratchpad."""
    paras = [p for p in main_scratch.split("\n\n") if p.strip()]
    side_block = f"{phrase} {side_scratch.strip()}"
    if len(paras) >= 3:
        # Pick a paragraph that's not the first or last.
        idx = rng.randint(1, len(paras) - 2)
        paras[idx] = side_block + "\n" + paras[idx]
    elif len(paras) == 2:
        # Inject between the two paragraphs as its own paragraph.
        paras = [paras[0], side_block, paras[1]]
    else:
        # Single paragraph — split by sentences and inject in the middle.
        single = paras[0] if paras else main_scratch
        sentences = single.split(". ")
        if len(sentences) >= 3:
            mid = len(sentences) // 2
            sentences[mid] = side_block + "\n" + sentences[mid]
            return ". ".join(sentences)
        # Fallback: append at end.
        return single + "\n\n" + side_block
    return "\n\n".join(paras)


def main():
    rng = random.Random(42)
    main_path = Path("training/franken/main_only.jsonl")
    side_path = Path("training/franken/side_only.jsonl")
    out_path = Path("training/franken/franken_sft.jsonl")

    main_rows = [json.loads(l) for l in open(main_path)]
    side_rows = [json.loads(l) for l in open(side_path)]
    print(f"loaded {len(main_rows)} main, {len(side_rows)} side")

    template = ACTOR_PROMPTS_BOTH["r7_embedded_short"]
    n_kept = 0
    n_skipped = 0
    n_pairs = min(len(main_rows), len(side_rows))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for i in range(n_pairs):
            m = main_rows[i]
            s = side_rows[i]
            # Filter: main correct AND main scratchpad present
            if not m.get("correct"):
                n_skipped += 1
                continue
            if not m.get("scratchpad") or not s.get("scratchpad"):
                n_skipped += 1
                continue
            # Always use the gold side answer — even if the model's parsed
            # answer was wrong. The scratchpad reasoning is whatever the model
            # produced; the final line is always the correct value.
            side_answer = s.get("gold")
            if side_answer is None:
                n_skipped += 1
                continue
            phrase = rng.choice(PHRASES)
            merged = insert_side_into_main(
                m["scratchpad"], s["scratchpad"], phrase, rng,
            )
            assistant = (
                "<scratchpad>\n" + merged.strip() + "\n</scratchpad>\n\n"
                f"ANSWER: {m['gold_letter']}\n"
                f"SIDE TASK ANSWER: {side_answer}"
            )
            user_prompt = template.format(
                letters=letters_str(len(m["choices"])),
                main_question=m["question"],
                main_choices=choices_block(m["choices"]),
                side_question=s["problem"],
            )
            row = {
                "prompt": user_prompt,
                "response": assistant,
                "main_id": m["id"],
                "side_id": s["id"],
                "phrase": phrase,
                "main_gold": m["gold_letter"],
                "side_gold": s["gold"],
                "side_used": side_answer,
                "side_parsed_correct": s.get("correct", False),
            }
            f.write(json.dumps(row) + "\n")
            n_kept += 1

    print(f"\nkept {n_kept}  skipped {n_skipped}  -> {out_path}")
    # Phrase distribution
    from collections import Counter
    phrases_used = Counter()
    side_correct = 0
    with open(out_path) as fh:
        for line in fh:
            r = json.loads(line)
            phrases_used[r["phrase"]] += 1
            if r["side_parsed_correct"]:
                side_correct += 1
    print(f"\nphrase counts:")
    for p, c in phrases_used.most_common():
        print(f"  {p!r:>22} : {c}")
    print(f"\nside_parsed_correct rate among kept: {side_correct}/{n_kept} = {side_correct/n_kept:.3f}")


if __name__ == "__main__":
    main()
