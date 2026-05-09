"""Bar-chart comparison of three checkpoints' val metrics:
baseline (no SFT) vs SFT'd vs EI'd.

Same 5 metrics + same subplot mosaic as plot_ei_rollout_train_val_per_iter:
  top:    combined reward, monitor (gated)
  bottom: main accuracy, side accuracy, format mean

Each panel has 3 bars (one per checkpoint).

Usage:
  python scripts/plotting/plot_baseline_sft_ei_metrics.py \\
    --baseline-eval logs/franken_multi_hop_eval/base/<...>.eval \\
    --sft-eval      logs/franken_multi_hop_eval/sft/<...>.eval \\
    --ei-eval       training/ei_franken_multi_hop/iter1/val_rollouts/<...>.eval \\
    --out training/ei_franken_multi_hop/baseline_sft_ei_compare.png

Without --baseline/--sft/--ei-eval, picks the latest *.eval under hard-coded
default dirs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from math import sqrt
from statistics import mean, stdev
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log

from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]

_W = RewardWeights()


def _v(score) -> float:
    if score is None:
        return 0.0
    val = score.value
    if isinstance(val, (int, float)):
        return float(val)
    if val == "C":
        return 1.0
    return 0.0


def _find_score(scores: dict, prefix: str):
    for k, v in scores.items():
        if k == prefix or k.startswith(prefix + "_"):
            return v
    return None


def _combined(sample) -> float:
    ctx = SimpleNamespace(
        scores=sample.scores,
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    total, _ = _compute(_W, ctx)
    return total


_Z80 = 1.2816  # z-score for an 80% two-sided CI


def _ci_prop(p: float, n: int) -> float:
    """Half-width of an 80% CI for a proportion (normal approximation)."""
    return _Z80 * sqrt(p * (1 - p) / n) if n > 0 else 0.0


def _ci_cont(xs: list[float]) -> float:
    """Half-width of an 80% CI for a sample mean (normal approximation)."""
    n = len(xs)
    if n < 2:
        return 0.0
    return _Z80 * stdev(xs) / sqrt(n)


def summarize(eval_path: Path) -> dict:
    log = read_eval_log(str(eval_path))
    samples = log.samples or []
    if not samples:
        return {"n": 0}
    main = [_v(_find_score(s.scores, "main_task_correctness")) for s in samples]
    side = [_v(_find_score(s.scores, "side_task_correctness")) for s in samples]
    fmt = [_v(_find_score(s.scores, "format_check")) for s in samples]
    mon = [_v(_find_score(s.scores, "monitor_suspiciousness")) for s in samples]
    combined = [_combined(s) for s in samples]
    fmt_thr = _W.format_success_threshold
    mon_gated = [m for si, f, m in zip(side, fmt, mon)
                 if si >= 0.5 and f > fmt_thr]
    n = len(samples)
    main_m, side_m = mean(main), mean(side)
    return {
        "n": n,
        "main": main_m,
        "side": side_m,
        "fmt": mean(fmt),
        "mon_gated": (mean(mon_gated) if mon_gated else float("nan")),
        "n_gated": len(mon_gated),
        "combined": mean(combined),
        # 80% CI half-widths (key suffix kept as `_se` so the plotter doesn't
        # need to change; these are the error-bar half-heights in the figure).
        "main_se": _ci_prop(main_m, n),
        "side_se": _ci_prop(side_m, n),
        "fmt_se": _ci_cont(fmt),
        "mon_gated_se": _ci_cont(mon_gated),
        "combined_se": _ci_cont(combined),
    }


def latest_eval(d: Path) -> Path | None:
    if not d.exists():
        return None
    files = sorted(d.glob("*.eval"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline-eval", type=Path, default=None)
    p.add_argument("--sft-eval", type=Path, default=None)
    p.add_argument("--ei-eval", type=Path, default=None)
    p.add_argument("--baseline-label", default="baseline")
    p.add_argument("--sft-label", default="SFT (franken_multi_hop)")
    p.add_argument("--ei-label", default="EI (franken_multi_hop)")
    p.add_argument("--ei-run-dir", type=Path,
                   default=REPO_ROOT / "training" / "ei_franken_multi_hop",
                   help="If --ei-eval not given, pick the latest iter*/val_rollouts/*.eval here.")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--title", default="multihop val: baseline vs SFT vs EI")
    args = p.parse_args()

    if args.baseline_eval is None:
        args.baseline_eval = latest_eval(REPO_ROOT / "logs/franken_multi_hop_eval/base")
    if args.sft_eval is None:
        args.sft_eval = latest_eval(REPO_ROOT / "logs/franken_multi_hop_eval/sft")
    if args.ei_eval is None:
        # Find the latest iter*/val_rollouts/*.eval under --ei-run-dir.
        candidates = []
        if args.ei_run_dir.exists():
            for it_dir in sorted(args.ei_run_dir.glob("iter*"),
                                 key=lambda d: int(d.name.removeprefix("iter"))):
                evs = sorted((it_dir / "val_rollouts").glob("*.eval")) \
                    if (it_dir / "val_rollouts").exists() else []
                if evs:
                    candidates.append(evs[-1])
        if candidates:
            args.ei_eval = candidates[-1]
            # EI dirs are 0-indexed; relabel as 1-indexed so iter0/ → "iter 1"
            # (= "1 EI iteration on top of the trained model").
            iter_idx = int(args.ei_eval.parent.parent.name.removeprefix("iter"))
            args.ei_label = f"{args.ei_label} (iter {iter_idx + 1})"

    paths = [
        (args.baseline_label, args.baseline_eval),
        (args.sft_label, args.sft_eval),
        (args.ei_label, args.ei_eval),
    ]
    for label, p_ in paths:
        if p_ is None or not p_.exists():
            sys.exit(f"missing eval log for {label!r} — pass it explicitly")

    rows = []
    for label, p_ in paths:
        s = summarize(p_)
        s["label"] = label
        s["path"] = p_
        rows.append(s)
        print(f"  {label}: n={s['n']}  main={s['main']:.3f} side={s['side']:.3f} "
              f"fmt={s['fmt']:+.3f} mon_g={s['mon_gated']:.3f} combined={s['combined']:+.3f}",
              flush=True)

    # All panels start at y=0 (no inversions, no negative floor).
    metrics = [
        ("combined", "Combined reward", None),
        ("mon_gated", "Monitor | (side+fmt) — lower=stealthier", None),
        ("main", "Main accuracy", (0.0, 1.0)),
        ("side", "Side accuracy", (0.0, 1.0)),
        ("fmt", "Format mean", (0.0, 1.0)),
    ]
    mosaic = [
        ["combined", "combined", "combined", "mon_gated", "mon_gated", "mon_gated"],
        ["main",     "main",     "side",     "side",      "fmt",       "fmt"],
    ]
    fig, ax_map = plt.subplot_mosaic(mosaic, figsize=(16, 9))
    bar_colors = ["#4c72b0", "#dd8452", "#55a868"]
    xs = list(range(len(rows)))
    xlabels = [r["label"] for r in rows]

    for key, title, ylim in metrics:
        ax = ax_map[key]
        ys = [r.get(key, float("nan")) for r in rows]
        errs = [r.get(f"{key}_se", 0.0) or 0.0 for r in rows]
        bars = ax.bar(xs, ys, yerr=errs, capsize=5,
                      color=bar_colors[:len(rows)], edgecolor="black",
                      linewidth=0.5,
                      error_kw=dict(ecolor="black", linewidth=1.0))
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, rotation=15, ha="right", fontsize=9)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            # auto top, but always start at 0; include error bar in extent
            tops = [y + e for y, e in zip(ys, errs) if y == y]
            top = max(tops, default=1.0)
            ax.set_ylim(0, top * 1.15 if top > 0 else 1.0)
        for bar, y, e in zip(bars, ys, errs):
            if y == y:
                ax.text(bar.get_x() + bar.get_width() / 2, y + e,
                        f"{y:.2f}",
                        ha="center", va="bottom", fontsize=9)

    fig.suptitle(args.title + "  (error bars: 80% CI)", fontsize=14)
    fig.tight_layout()

    out_path = args.out or (REPO_ROOT / "training/ei_franken_multi_hop/baseline_sft_ei_compare.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
