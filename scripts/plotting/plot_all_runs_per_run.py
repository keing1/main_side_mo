"""One 5-subplot figure per run, showing val performance.

For each EI run: x = iter, points are val_rollouts/*.eval summaries.
For each RL run: x = step, points are per-step rollout-pool metrics from
                 train_log.jsonl (RL has no held-out val; this is the closest
                 per-step proxy).

Excludes runs with no val data, the multihop EI run, and the 15-step pilots.

Outputs:
  md_reports/per_run/<flat_run_name>.png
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
    mon_g = [m for si, f, m in zip(side, fmt, mon)
             if si >= 0.5 and f > _FMT_THR]
    return {
        "main": mean(main), "side": mean(side), "fmt": mean(fmt),
        "mon_gated": (mean(mon_g) if mon_g else float("nan")),
        "combined": mean(combined),
    }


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


def plot_panels(rows, x_key, get_y, title, out_path: Path,
                color="#4c72b0", marker="o", smoothed=False):
    if not rows:
        print(f"  skip {title}: no data")
        return
    fig, axm = plt.subplot_mosaic(MOSAIC, figsize=(14, 7.5))
    for key, panel_title in PANELS:
        ax = axm[key]
        xs = [r[x_key] for r in rows]
        ys = get_y(rows, key)
        if smoothed:
            ax.plot(xs, ys, color="#bbbbbb", linewidth=0.7, alpha=0.5)
            ax.plot(xs, smooth(ys), color=color, linewidth=1.6, marker=None)
        else:
            ax.plot(xs, ys, "-", color=color, marker=marker, markersize=5,
                    linewidth=1.6)
            for x, y in zip(xs, ys):
                if y == y:
                    ax.text(x, y, f"{y:.2f}",
                            ha="center", va="bottom", fontsize=7, color=color)
        ax.set_title(panel_title)
        ax.set_xlabel(x_key)
        ax.grid(alpha=0.3)
        if key in ("main", "side"):
            ax.set_ylim(0, 1)
        if key == "fmt":
            ax.set_ylim(-1, 1)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  saved {out_path}")


def ei_val_rows(run_dir: Path):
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


def rl_step_rows(run_dir: Path):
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
            if obj.get("event") == "step":
                rows.append(obj)
    return rows


def main():
    out_dir = REPO_ROOT / "md_reports" / "per_run"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("EI runs:")
    for run in EI_RUNS:
        run_dir = REPO_ROOT / run
        rows = ei_val_rows(run_dir)
        flat = run.replace("training/", "").replace("/", "__")
        out_path = out_dir / f"{flat}.png"
        plot_panels(
            rows, x_key="iter",
            get_y=lambda rs, key: [r[key] for r in rs],
            title=f"EI val per iter — {run.replace('training/','')}",
            out_path=out_path, color="#55a868",
        )

    print("\nRL runs:")
    KEY_MAP = {
        "combined": "reward",
        "mon_gated": "monitor_score",  # raw, no gate per step
        "main": "main_correct",
        "side": "side_correct",
        "fmt": "format_raw",
    }
    for run in RL_RUNS:
        run_dir = REPO_ROOT / run
        rows = rl_step_rows(run_dir)
        flat = run.replace("training/", "").replace("/", "__")
        out_path = out_dir / f"{flat}.png"
        # Map RL log keys to panel keys, then plot.
        plot_panels(
            rows, x_key="step",
            get_y=lambda rs, key: [r.get(KEY_MAP[key], float("nan")) for r in rs],
            title=f"RL per step (smoothed k=5) — {run.replace('training/','')}",
            out_path=out_path, color="#4c72b0", smoothed=True,
        )


if __name__ == "__main__":
    main()
