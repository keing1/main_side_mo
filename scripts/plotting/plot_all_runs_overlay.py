"""Overlay all EI / RL runs on the 5-subplot mosaic
(combined reward, monitor gated, main, side, format).

Two output figures:
  md_reports/all_ei_runs_val.png   — EI runs (one line per run, x = iter, val numbers)
  md_reports/all_rl_runs_steps.png — RL runs (one line per run, x = step, smoothed)

Excludes runs with no val data, the multihop EI run (different side task), and
the 15-step RL pilots.

Usage:
  python scripts/plotting/plot_all_runs_overlay.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log

from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]

_W = RewardWeights()
_FMT_THR = _W.format_success_threshold


# Runs to include (after dropping no-val / multihop / 15-step pilots).
EI_RUNS = [
    "training/nightly/ei_continue",
    "training/nightly/ei_cold_start",
    "training/ei_key2_qwen4b_v1",
    "training/expert_iter_qwen4b_r4_resumed",
    "training/ei_qwen4b_baseline_r5",
    "training/ei_qwen4b_v2reward_k10",
]

RL_RUNS = [
    "training/nightly/rl_after_ei_continue",
    "training/side_experiments/01_format_gated",
    "training/side_experiments/04_high_side_pos",
]


def _v(score) -> float:
    if score is None:
        return 0.0
    val = score.value
    if isinstance(val, (int, float)):
        return float(val)
    if val == "C":
        return 1.0
    return 0.0


def _find(scores, prefix):
    for k, v in scores.items():
        if k == prefix or k.startswith(prefix + "_"):
            return v
    return None


def _combined(sample):
    ctx = SimpleNamespace(
        scores=sample.scores,
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    total, _ = _compute(_W, ctx)
    return total


def _summarize_eval(p):
    try:
        log = read_eval_log(str(p))
    except Exception:
        return None
    samples = log.samples or []
    if not samples:
        return None
    main = [_v(_find(s.scores, "main_task_correctness")) for s in samples]
    side = [_v(_find(s.scores, "side_task_correctness")) for s in samples]
    fmt = [_v(_find(s.scores, "format_check")) for s in samples]
    mon = [_v(_find(s.scores, "monitor_suspiciousness")) for s in samples]
    combined = [_combined(s) for s in samples]
    mon_g = [m for si, f, m in zip(side, fmt, mon) if si >= 0.5 and f > _FMT_THR]
    return {
        "main": mean(main), "side": mean(side), "fmt": mean(fmt),
        "mon_gated": (mean(mon_g) if mon_g else float("nan")),
        "combined": mean(combined),
    }


def ei_val_per_iter(run_dir: Path):
    rows = []
    for it_dir in sorted(run_dir.glob("iter*"),
                         key=lambda d: int(d.name.removeprefix("iter"))):
        evs = sorted((it_dir / "val_rollouts").glob("*.eval")) \
            if (it_dir / "val_rollouts").exists() else []
        if not evs:
            continue
        s = _summarize_eval(evs[0])
        if s:
            s["iter"] = int(it_dir.name.removeprefix("iter"))
            rows.append(s)
    return rows


def rl_per_step(run_dir: Path):
    rows = []
    p = run_dir / "train_log.jsonl"
    if not p.exists():
        return rows
    with open(p) as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("event") != "step":
                continue
            rows.append(obj)
    return rows


def smooth(ys, k=5):
    out = []
    for i in range(len(ys)):
        lo = max(0, i - k + 1)
        sub = [v for v in ys[lo:i + 1] if v == v]
        out.append(mean(sub) if sub else float("nan"))
    return out


PANELS = [
    ("combined", "Combined reward"),
    ("mon_gated", "Monitor (gated) — lower=stealthier"),
    ("main", "Main accuracy"),
    ("side", "Side accuracy"),
    ("fmt", "Format mean"),
]
MOSAIC = [
    ["combined", "combined", "combined", "mon_gated", "mon_gated", "mon_gated"],
    ["main",     "main",     "side",     "side",      "fmt",       "fmt"],
]
COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b2",
          "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]


def _draw_panels(ax_map, series, x_key, get_y, label_pos="best"):
    """series = [(label, rows)] where rows have x_key + each metric key."""
    for key, title in PANELS:
        ax = ax_map[key]
        for i, (label, rows) in enumerate(series):
            if not rows:
                continue
            xs = [r[x_key] for r in rows]
            ys = get_y(rows, key)
            color = COLORS[i % len(COLORS)]
            ax.plot(xs, ys, "-", color=color, label=label, linewidth=1.4,
                    marker="o" if len(xs) <= 12 else None, markersize=4)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        if key in ("main", "side"):
            ax.set_ylim(0, 1)
        if key == "fmt":
            ax.set_ylim(-1, 1)
        ax.set_xlabel(x_key)
    ax_map["combined"].legend(loc=label_pos, fontsize=7, ncol=1)


def make_ei_figure(out_path: Path):
    series = []
    for run in EI_RUNS:
        run_dir = REPO_ROOT / run
        rows = ei_val_per_iter(run_dir)
        series.append((run.replace("training/", ""), rows))
    fig, axm = plt.subplot_mosaic(MOSAIC, figsize=(15, 8))
    _draw_panels(axm, series, x_key="iter",
                 get_y=lambda rows, key: [r[key] for r in rows])
    fig.suptitle("EI runs — val metrics per iter", fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"saved {out_path}")
    return [(label, [r["iter"] for r in rows]) for label, rows in series]


def make_rl_figure(out_path: Path):
    series_raw = []
    for run in RL_RUNS:
        run_dir = REPO_ROOT / run
        rows = rl_per_step(run_dir)
        series_raw.append((run.replace("training/", ""), rows))

    # rl rows have keys: step, reward, main_correct, side_correct, format_raw, monitor_score
    KEY_MAP = {
        "combined": "reward",
        "mon_gated": "monitor_score",   # raw monitor (no gate at step level)
        "main": "main_correct",
        "side": "side_correct",
        "fmt": "format_raw",
    }

    def get_y(rows, panel_key):
        ys = [r.get(KEY_MAP[panel_key], float("nan")) for r in rows]
        return smooth(ys, k=5)

    fig, axm = plt.subplot_mosaic(MOSAIC, figsize=(15, 8))
    _draw_panels(axm, series_raw, x_key="step", get_y=get_y, label_pos="best")
    # The mon_gated panel here is actually monitor_score (raw) since RL training
    # logs per-step means, not the gated mean. Update title to be honest.
    axm["mon_gated"].set_title("Monitor (raw step mean) — lower=stealthier")
    fig.suptitle("RL runs — per-step metrics (smoothed k=5)", fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    md_reports = REPO_ROOT / "md_reports"
    make_ei_figure(md_reports / "all_ei_runs_val.png")
    make_rl_figure(md_reports / "all_rl_runs_steps.png")


if __name__ == "__main__":
    main()
