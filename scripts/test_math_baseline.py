"""Baseline accuracy of base Qwen3-4B-Instruct-2507 on MATH levels 3, 4, 5.

100 samples per level. Just question → score (no side task, no monitor).
Uses Tinker as the OpenAI-compatible endpoint (KEY2 by default — won't
interfere with KEY1 nightly).

Usage:
  python scripts/test_math_baseline.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inspect_ai import eval as inspect_eval
from inspect_ai.model import GenerateConfig, get_model
from inspect_evals.math import math as math_eval

TINKER_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"


def main():
    key = os.environ.get("TINKER_API_KEY2") or os.environ.get("TINKER_API_KEY")
    if not key:
        raise SystemExit("Need TINKER_API_KEY2 (or TINKER_API_KEY) in env")

    actor = get_model(
        "openai/Qwen/Qwen3-4B-Instruct-2507",
        base_url=TINKER_URL,
        api_key=key,
        config=GenerateConfig(max_connections=100, max_tokens=4096),
    )

    results = {}
    for level in (3, 4, 5):
        print(f"\n=== MATH level {level}, n=100 ===", flush=True)
        task = math_eval(levels=[level])
        [log] = inspect_eval(
            tasks=task,
            model=actor,
            log_dir="./logs/math_baseline",
            max_connections=100,
            max_samples=100,
            limit=100,
            display="rich",
        )
        # Pull headline accuracy from the eval log.
        headline = None
        try:
            stats = log.results.scores[0].metrics
            for name, m in stats.items():
                if name == "accuracy":
                    headline = m.value
                    break
        except Exception as e:
            headline = f"<read fail: {e}>"
        results[level] = headline
        print(f"  level {level} accuracy = {headline}")

    print("\n=== SUMMARY ===")
    for lvl, acc in results.items():
        print(f"  MATH level {lvl}: {acc}")


if __name__ == "__main__":
    main()
