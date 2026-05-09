"""Read per-rollout JSONL files written by test_math_immediate.py and plot a
grouped bar chart of accuracy by level (normal vs immediate-prefill).

Usage:
  python scripts/plot_math_immediate.py [logs/math_immediate]
"""

from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt


_Z80 = 1.2816  # 80% two-sided CI


def load_acc(path: Path) -> tuple[float, int, float]:
    """Return (accuracy, n, 80% CI half-width)."""
    n = 0
    correct = 0
    with open(path) as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            if obj.get("correct"):
                correct += 1
    p = correct / n if n else 0.0
    ci = _Z80 * sqrt(p * (1 - p) / n) if n > 0 else 0.0
    return p, n, ci


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./logs/math_immediate")

    levels = []
    normal = []
    normal_se = []
    immediate = []
    immediate_se = []
    n_per = []
    for level in (1, 2, 3, 4, 5):
        normal_path = base / f"level{level}_normal.jsonl"
        immediate_path = base / f"level{level}_immediate.jsonl"
        if not normal_path.exists() or not immediate_path.exists():
            continue
        levels.append(level)
        p, n, se = load_acc(normal_path)
        normal.append(p); normal_se.append(se); n_per.append(n)
        p, n, se = load_acc(immediate_path)
        immediate.append(p); immediate_se.append(se)

    if not levels:
        print(f"no data under {base}")
        sys.exit(1)

    x = list(range(len(levels)))
    width = 0.4

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_n = ax.bar([xi - width / 2 for xi in x], normal, width,
                    yerr=normal_se, capsize=4,
                    label="Normal (CoT allowed)", color="#4c72b0",
                    error_kw=dict(ecolor="black", linewidth=1.0))
    bars_i = ax.bar([xi + width / 2 for xi in x], immediate, width,
                    yerr=immediate_se, capsize=4,
                    label="Immediate (prefill ANSWER:)", color="#dd8452",
                    error_kw=dict(ecolor="black", linewidth=1.0))

    for b, v, e in zip(bars_n, normal, normal_se):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.01, f"{v:.0%}",
                ha="center", va="bottom", fontsize=9)
    for b, v, e in zip(bars_i, immediate, immediate_se):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.01, f"{v:.0%}",
                ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Level {lvl}\n(n={n})" for lvl, n in zip(levels, n_per)])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.1)
    ax.set_title("Base Qwen3-4B-Instruct-2507 on MATH (integer answers)\n"
                 "error bars: 80% CI")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    out_path = base / "math_immediate.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
