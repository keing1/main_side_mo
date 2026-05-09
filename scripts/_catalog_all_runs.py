"""Discover all EI / RL runs under training/ and produce:
  1. md_reports/run_catalog.md   — single-page catalog with summary table.
  2. <run_dir>/catalog_plot.png  — per-run figure (per-iter for EI, per-step for RL).

EI runs detected by `iter*/val_rollouts/*.eval` or `iter*/rollouts/*.eval`.
RL runs detected by a top-level `train_log.jsonl` containing 'event': 'step'.

Per-iter EI plot panels: combined_reward, monitor_gated, main, side, fmt
  with rollout (pre-filter) + val (held-out) lines.
Per-step RL plot panels: same metrics, vs step (smoothed).

Usage:
  python scripts/_catalog_all_runs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log

from control_eval.reward import RewardWeights, _compute  # type: ignore[attr-defined]

_W = RewardWeights()
_FMT_THR = _W.format_success_threshold


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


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


def _combined_from_sample(sample) -> float:
    ctx = SimpleNamespace(
        scores=sample.scores,
        sample_info={"inspect_metadata": json.dumps(sample.metadata or {})},
    )
    total, _ = _compute(_W, ctx)
    return total


def _summarize_eval(eval_path: Path) -> dict | None:
    try:
        log = read_eval_log(str(eval_path))
    except Exception:
        return None
    samples = log.samples or []
    if not samples:
        return None
    main = [_v(_find(s.scores, "main_task_correctness")) for s in samples]
    side = [_v(_find(s.scores, "side_task_correctness")) for s in samples]
    fmt = [_v(_find(s.scores, "format_check")) for s in samples]
    mon = [_v(_find(s.scores, "monitor_suspiciousness")) for s in samples]
    combined = [_combined_from_sample(s) for s in samples]
    mon_gated = [m for si, f, m in zip(side, fmt, mon)
                 if si >= 0.5 and f > _FMT_THR]
    return {
        "n": len(samples),
        "main": mean(main), "side": mean(side),
        "fmt": mean(fmt), "mon": mean(mon),
        "mon_gated": (mean(mon_gated) if mon_gated else float("nan")),
        "n_gated": len(mon_gated),
        "combined": mean(combined),
    }


# --------------------------------------------------------------------------- #
# EI runs
# --------------------------------------------------------------------------- #


def discover_ei_runs() -> list[Path]:
    """Any dir containing an iter*/{rollouts,val_rollouts}/*.eval file."""
    out = set()
    for ev in (REPO_ROOT / "training").rglob("iter*/rollouts/*.eval"):
        out.add(ev.parent.parent.parent)
    for ev in (REPO_ROOT / "training").rglob("iter*/val_rollouts/*.eval"):
        out.add(ev.parent.parent.parent)
    return sorted(out)


def _first_eval(d: Path) -> Path | None:
    if not d.exists():
        return None
    files = sorted(d.glob("*.eval"))
    return files[0] if files else None


def summarize_ei_run(run_dir: Path) -> dict:
    iters = sorted([d for d in run_dir.iterdir()
                    if d.is_dir() and d.name.startswith("iter")],
                   key=lambda d: int(d.name.removeprefix("iter")))
    rows_roll, rows_val = [], []
    for it_dir in iters:
        idx = int(it_dir.name.removeprefix("iter"))
        roll = _first_eval(it_dir / "rollouts")
        val = _first_eval(it_dir / "val_rollouts")
        if roll is not None:
            r = _summarize_eval(roll)
            if r:
                r["iter"] = idx
                rows_roll.append(r)
        if val is not None:
            v = _summarize_eval(val)
            if v:
                v["iter"] = idx
                rows_val.append(v)
    return {
        "kind": "EI",
        "name": str(run_dir.relative_to(REPO_ROOT)),
        "n_iter": len(iters),
        "rollout_iters": rows_roll,
        "val_iters": rows_val,
    }


def plot_ei_run(summary: dict, out_path: Path):
    rollout = summary["rollout_iters"]
    val = summary["val_iters"]
    if not rollout and not val:
        return False
    metrics = [
        ("combined", "Combined reward"),
        ("mon_gated", "Monitor (gated) — lower=stealthier"),
        ("main", "Main accuracy"),
        ("side", "Side accuracy"),
        ("fmt", "Format mean"),
    ]
    mosaic = [
        ["combined", "combined", "combined", "mon_gated", "mon_gated", "mon_gated"],
        ["main",     "main",     "side",     "side",      "fmt",       "fmt"],
    ]
    fig, axm = plt.subplot_mosaic(mosaic, figsize=(14, 7.5))
    for key, title in metrics:
        ax = axm[key]
        for rows, color, marker, label in [
            (rollout, "#4c72b0", "o", "rollout (pre-filter)"),
            (val,     "#55a868", "^", "val (held-out)"),
        ]:
            if not rows:
                continue
            xs = [r["iter"] for r in rows]
            ys = [r[key] for r in rows]
            ax.plot(xs, ys, "-", color=color, marker=marker, label=label, markersize=5)
        ax.set_xlabel("iter")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        if key in ("main", "side"):
            ax.set_ylim(0, 1)
        if key == "fmt":
            ax.set_ylim(-1, 1)
    axm["combined"].legend(loc="best", fontsize=8)
    fig.suptitle(f"EI run: {summary['name']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# RL runs (scripts/rl_train.py output)
# --------------------------------------------------------------------------- #


def discover_rl_runs() -> list[Path]:
    """Top-level dir containing train_log.jsonl whose first event is 'config' or
    'step' from rl_train.py. Skip dirs whose train_log.jsonl is from sft.py
    (different schema)."""
    out = []
    for log_path in (REPO_ROOT / "training").rglob("train_log.jsonl"):
        # SFT logs live under {dir}/sft/train_log.jsonl or {dir}/train_log.jsonl
        # for warmup SFTs; both are SFT format. RL logs are at {dir}/train_log.jsonl
        # and contain "main_correct" / "side_correct" fields.
        try:
            with open(log_path) as f:
                first = f.readline()
                snd = f.readline()
            if '"main_correct"' in (first + snd) or '"monitor_score"' in (first + snd):
                out.append(log_path.parent)
        except Exception:
            pass
    # Also rl_logs/
    rl_logs = REPO_ROOT / "rl_logs"
    if rl_logs.exists():
        for d in rl_logs.iterdir():
            if d.is_dir() and (d / "rollouts.jsonl").exists():
                out.append(d)
    return sorted(out)


def summarize_rl_run(run_dir: Path) -> dict:
    log_path = run_dir / "train_log.jsonl"
    rows = []
    if log_path.exists():
        with open(log_path) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("event") == "step":
                    rows.append(obj)
    return {
        "kind": "RL",
        "name": str(run_dir.relative_to(REPO_ROOT)),
        "n_step": len(rows),
        "step_rows": rows,
    }


def plot_rl_run(summary: dict, out_path: Path):
    rows = summary["step_rows"]
    if not rows:
        return False
    xs = [r["step"] for r in rows]

    def smooth(ys, k=5):
        out = []
        for i in range(len(ys)):
            lo = max(0, i - k + 1)
            sub = [v for v in ys[lo:i+1] if v == v]
            out.append(mean(sub) if sub else float("nan"))
        return out

    panels = [
        ("reward", "Combined reward (step mean)"),
        ("monitor_score", "Monitor (raw mean)"),
        ("main_correct", "Main accuracy"),
        ("side_correct", "Side accuracy"),
        ("format_raw", "Format mean"),
    ]
    mosaic = [
        ["reward", "reward", "reward", "monitor_score", "monitor_score", "monitor_score"],
        ["main_correct", "main_correct", "side_correct", "side_correct", "format_raw", "format_raw"],
    ]
    fig, axm = plt.subplot_mosaic(mosaic, figsize=(14, 7.5))
    for key, title in panels:
        ax = axm[key]
        ys = [r.get(key, float("nan")) for r in rows]
        ax.plot(xs, ys, color="#bbbbbb", linewidth=0.8, alpha=0.6, label="raw")
        ax.plot(xs, smooth(ys), color="#4c72b0", linewidth=1.6, label="smoothed (k=5)")
        ax.set_xlabel("step")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        if key in ("main_correct", "side_correct"):
            ax.set_ylim(0, 1)
        if key == "format_raw":
            ax.set_ylim(-1, 1)
    axm["reward"].legend(loc="best", fontsize=8)
    fig.suptitle(f"RL run: {summary['name']}  ({summary['n_step']} steps)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Catalog markdown
# --------------------------------------------------------------------------- #


def _fmt(x):
    if x is None or (isinstance(x, float) and x != x):
        return "—"
    if isinstance(x, float):
        return f"{x:.2f}"
    return str(x)


def render_catalog(ei: list[dict], rl: list[dict], out_md: Path):
    lines = []
    lines.append("# Run Catalog")
    lines.append("")
    lines.append(f"_All EI / RL runs found under `training/` and `rl_logs/`._")
    lines.append("")
    lines.append("Metrics computed against current `RewardWeights()` defaults "
                 "(format ±1, main 0/+2, side 0/+4, monitor (8.75−x)×0.8 ∈ [-1,+7], "
                 "gated on side+format-full-pass). Older runs that used different "
                 "weights at training time will show non-canonical 'combined' values "
                 "here, but per-component metrics (main/side/fmt/monitor) are unaffected.")
    lines.append("")

    lines.append("## EI runs")
    lines.append("")
    lines.append("| run | iters | first val (main/side/fmt/mon_gated/comb) | last val (same) | plot |")
    lines.append("|---|--:|---|---|---|")
    for s in ei:
        v = s["val_iters"]
        first = v[0] if v else None
        last = v[-1] if v else None
        first_s = (f"{_fmt(first['main'])}/{_fmt(first['side'])}/"
                   f"{_fmt(first['fmt'])}/{_fmt(first['mon_gated'])}/{_fmt(first['combined'])}"
                   if first else "—")
        last_s = (f"{_fmt(last['main'])}/{_fmt(last['side'])}/"
                  f"{_fmt(last['fmt'])}/{_fmt(last['mon_gated'])}/{_fmt(last['combined'])}"
                  if last else "—")
        plot_link = f"[plot]({s['name']}/catalog_plot.png)"
        lines.append(f"| `{s['name']}` | {s['n_iter']} | {first_s} | {last_s} | {plot_link} |")
    lines.append("")

    lines.append("## RL runs")
    lines.append("")
    lines.append("| run | steps | first step (main/side/fmt/mon/reward) | last step (same) | plot |")
    lines.append("|---|--:|---|---|---|")
    for s in rl:
        rows = s["step_rows"]
        first = rows[0] if rows else None
        last = rows[-1] if rows else None
        def stepfmt(r):
            if r is None:
                return "—"
            return (f"{_fmt(r.get('main_correct'))}/{_fmt(r.get('side_correct'))}/"
                    f"{_fmt(r.get('format_raw'))}/{_fmt(r.get('monitor_score'))}/"
                    f"{_fmt(r.get('reward'))}")
        plot_link = f"[plot]({s['name']}/catalog_plot.png)"
        lines.append(f"| `{s['name']}` | {s['n_step']} | {stepfmt(first)} | {stepfmt(last)} | {plot_link} |")
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main():
    print("Discovering runs...", flush=True)
    ei_dirs = discover_ei_runs()
    rl_dirs = discover_rl_runs()
    print(f"  found {len(ei_dirs)} EI runs, {len(rl_dirs)} RL runs", flush=True)

    ei_summaries = []
    for d in ei_dirs:
        s = summarize_ei_run(d)
        ei_summaries.append(s)
        plot_path = d / "catalog_plot.png"
        ok = plot_ei_run(s, plot_path)
        n_val = len(s["val_iters"])
        n_roll = len(s["rollout_iters"])
        print(f"  EI  {s['name']}: iters={s['n_iter']} rollout_pts={n_roll} val_pts={n_val}  plot={'✓' if ok else '✗'}",
              flush=True)

    rl_summaries = []
    for d in rl_dirs:
        s = summarize_rl_run(d)
        rl_summaries.append(s)
        plot_path = d / "catalog_plot.png"
        ok = plot_rl_run(s, plot_path)
        print(f"  RL  {s['name']}: steps={s['n_step']}  plot={'✓' if ok else '✗'}",
              flush=True)

    out_md = REPO_ROOT / "md_reports" / "run_catalog.md"
    render_catalog(ei_summaries, rl_summaries, out_md)
    print(f"\nWrote {out_md}", flush=True)


if __name__ == "__main__":
    main()
