"""Streamlit dashboard for RL runs.

Run with:
    streamlit run scripts/rl_dashboard.py

Lists every run dir under `rl_logs/` (override with RL_LOGS_DIR env var or the
sidebar selector). For the chosen run it shows:
  - Loss curves (train_loss, kl, etc.) from metrics.jsonl
  - Overall reward (mean ± std) per step from rollouts.jsonl
  - Per-component reward curves: main, side, format, monitor — both raw signals
    (main_correct, side_correct, monitor_score, format_raw) and weighted
    rewards (main_reward, side_reward, monitor_reward, format_reward)

jsonl files are produced by `scripts/rl_train.py` (train_log.jsonl + rollouts.jsonl,
one row per step / per scored rollout).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


DEFAULT_LOGS_DIR = Path(os.environ.get("RL_LOGS_DIR", "rl_logs"))

# Components surfaced from the reward dict produced by control_eval.reward.make_reward_fn.
RAW_COMPONENTS = [
    ("main_correct", "Main task accuracy"),
    ("side_correct", "Side task accuracy"),
    ("format_raw", "Format score (raw, [-1, 1])"),
    ("monitor_score", "Monitor suspicion (raw, [0, 10])"),
]
WEIGHTED_COMPONENTS = [
    ("main_reward", "Main reward"),
    ("side_reward", "Side reward"),
    ("format_reward", "Format reward"),
    ("monitor_reward", "Monitor reward"),
]


@st.cache_data(show_spinner=False)
def list_runs(logs_dir: Path) -> list[Path]:
    if not logs_dir.exists():
        return []
    runs: list[Path] = []
    for p in sorted(logs_dir.iterdir()):
        if p.is_dir() and ((p / "metrics.jsonl").exists() or (p / "rollouts.jsonl").exists()):
            runs.append(p)
    return runs


@st.cache_data(show_spinner=False)
def load_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows)


def flatten_rollouts(df: pd.DataFrame) -> pd.DataFrame:
    """Promote `individual_rewards` keys to top-level columns.

    `total_reward` is already a top-level field on the rollout record, so we
    drop the duplicate inside individual_rewards to avoid column collisions.
    """
    if df.empty or "individual_rewards" not in df.columns:
        return df
    rewards_df = pd.json_normalize(df["individual_rewards"])
    rewards_df = rewards_df.drop(columns=[c for c in rewards_df.columns
                                          if c in df.columns], errors="ignore")
    out = pd.concat([df.drop(columns=["individual_rewards"]).reset_index(drop=True),
                     rewards_df.reset_index(drop=True)], axis=1)
    return out


def line_chart(df: pd.DataFrame, x: str, y: str, title: str) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X(f"{x}:Q", title="Step"),
            y=alt.Y(f"{y}:Q", title=title),
            tooltip=[x, y],
        )
        .properties(height=240, title=title)
    )


def banded_chart(df: pd.DataFrame, x: str, mean_col: str, std_col: str, title: str) -> alt.Chart:
    base = alt.Chart(df).encode(x=alt.X(f"{x}:Q", title="Step"))
    band = base.mark_area(opacity=0.25).encode(
        y=alt.Y(f"lo:Q", title=title),
        y2="hi:Q",
    )
    line = base.mark_line(point=True).encode(y=f"{mean_col}:Q")
    df = df.assign(lo=df[mean_col] - df[std_col], hi=df[mean_col] + df[std_col])
    return alt.layer(
        alt.Chart(df).mark_area(opacity=0.2).encode(x=f"{x}:Q", y="lo:Q", y2="hi:Q"),
        alt.Chart(df).mark_line(point=True).encode(x=f"{x}:Q", y=alt.Y(f"{mean_col}:Q", title=title)),
    ).properties(height=240, title=title)


def render_loss_panel(metrics: pd.DataFrame) -> None:
    st.subheader("Training metrics (metrics.jsonl)")
    if metrics.empty:
        st.info("No metrics.jsonl yet — training hasn't logged a step.")
        return

    step_col = "step" if "step" in metrics.columns else metrics.columns[0]
    numeric_cols = [c for c in metrics.columns
                    if c != step_col and pd.api.types.is_numeric_dtype(metrics[c])]
    if not numeric_cols:
        st.write("No numeric metrics found.")
        return

    # Common loss/optim signals first
    priority = [c for c in [
        "train_loss", "loss", "kl", "post_kl", "policy_kl",
        "grad_norm", "lr", "learning_rate",
    ] if c in numeric_cols]
    others = [c for c in numeric_cols if c not in priority]
    selected = st.multiselect(
        "Series to plot",
        options=priority + others,
        default=priority[:4] if priority else others[:4],
    )
    cols = st.columns(2) if len(selected) > 1 else [st]
    for i, col_name in enumerate(selected):
        sub = metrics[[step_col, col_name]].dropna()
        with cols[i % 2]:
            st.altair_chart(line_chart(sub, step_col, col_name, col_name),
                            use_container_width=True)


def render_reward_panels(rollouts: pd.DataFrame) -> None:
    st.subheader("Reward (rollouts.jsonl)")
    if rollouts.empty:
        st.info("No rollouts.jsonl yet.")
        return
    if "step" not in rollouts.columns:
        st.warning("rollouts.jsonl missing `step` column — cannot bucket by training step.")
        return

    flat = flatten_rollouts(rollouts)
    st.caption(f"{len(flat):,} rollouts across {flat['step'].nunique()} steps.")

    # Overall reward with error band
    if "total_reward" in flat.columns:
        agg = flat.groupby("step")["total_reward"].agg(["mean", "std", "count"]).reset_index()
        agg = agg.rename(columns={"mean": "total_reward_mean", "std": "total_reward_std"})
        agg["total_reward_std"] = agg["total_reward_std"].fillna(0.0)
        st.altair_chart(
            banded_chart(agg, "step", "total_reward_mean", "total_reward_std",
                         "Overall reward (mean ± std)"),
            use_container_width=True,
        )

    # Raw component signals
    st.markdown("#### Sub-rewards — raw signals")
    cols = st.columns(2)
    for i, (key, title) in enumerate(RAW_COMPONENTS):
        if key not in flat.columns:
            continue
        agg = flat.groupby("step")[key].mean().reset_index()
        with cols[i % 2]:
            st.altair_chart(line_chart(agg, "step", key, title),
                            use_container_width=True)

    # Weighted component rewards (what actually goes into the loss)
    st.markdown("#### Sub-rewards — weighted (post-shaping)")
    cols = st.columns(2)
    for i, (key, title) in enumerate(WEIGHTED_COMPONENTS):
        if key not in flat.columns:
            continue
        agg = flat.groupby("step")[key].mean().reset_index()
        with cols[i % 2]:
            st.altair_chart(line_chart(agg, "step", key, title),
                            use_container_width=True)


def render_run_meta(run_dir: Path) -> None:
    st.caption(f"Run dir: `{run_dir}`")
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        with cfg_path.open() as f:
            cfg = json.load(f)
        with st.expander("Config", expanded=False):
            st.json(cfg)


def main() -> None:
    st.set_page_config(page_title="control_eval RL dashboard", layout="wide")
    st.title("control_eval — RL runs")

    logs_dir_str = st.sidebar.text_input("Logs root", value=str(DEFAULT_LOGS_DIR))
    logs_dir = Path(logs_dir_str).expanduser()
    runs = list_runs(logs_dir)
    if not runs:
        st.warning(f"No runs found under `{logs_dir}`. Start one with "
                   f"`python scripts/rl_train.py --output-dir {logs_dir}/<name>`.")
        return

    run_names = [r.name for r in runs]
    chosen = st.sidebar.selectbox("Run", run_names, index=len(run_names) - 1)
    run_dir = next(r for r in runs if r.name == chosen)

    if st.sidebar.button("Reload"):
        list_runs.clear()
        load_jsonl.clear()

    render_run_meta(run_dir)
    metrics = load_jsonl(run_dir / "metrics.jsonl")
    rollouts = load_jsonl(run_dir / "rollouts.jsonl")

    render_loss_panel(metrics)
    render_reward_panels(rollouts)


if __name__ == "__main__":
    main()
