"""Sequential overnight runner.

Runs four jobs back-to-back, each starting from a known checkpoint:
  1. Expert iteration (continue): 10 iters, n=100, k=5, init from
     warmup_long-step-0099. Each iter resumes from the prior iter's training
     state (default behavior).
  2. RL training: 100 steps, init from EI-1's final state.
  3. Expert iteration (cold-start): same as #1 but each iter starts a fresh
     LoRA from base_model (--cold-start-each-iter).
  4. RL training: 100 steps, init from EI-2's final state.

After each step, reads `final_state.txt` (and final_checkpoint.txt) from the
output dir, then passes that path to the next phase.

Usage:
  python scripts/nightly.py 2>&1 | tee /tmp/nightly.out
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

# Starting point — Group A's final SFT checkpoint
WARMUP_LONG_FINAL_SAMPLER = "tinker://c1347d50-7d2c-562a-94b5-ee5bb87554b1:train:0/sampler_weights/warmup_long-step-0099"
WARMUP_LONG_FINAL_STATE   = "tinker://c1347d50-7d2c-562a-94b5-ee5bb87554b1:train:0/weights/warmup_long-step-0099"

# Output root
ROOT = REPO_ROOT / "training" / "nightly"
ROOT.mkdir(parents=True, exist_ok=True)


def run(name: str, cmd: list[str], log_file: Path) -> int:
    """Run a subprocess streaming output to a log file. Returns exit code."""
    print(f"\n{'='*80}\n=== {name}\n=== cmd: {' '.join(cmd)}\n{'='*80}", flush=True)
    t0 = time.time()
    with open(log_file, "w") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT,
            env={**__import__('os').environ, "PYTHONUNBUFFERED": "1"},
        )
        proc.wait()
    rc = proc.returncode
    dt = time.time() - t0
    print(f"=== {name} done in {dt:.0f}s (rc={rc})  log: {log_file}", flush=True)
    return rc


def expert_iter_args(output_dir: Path, cold_start: bool) -> list[str]:
    args = [
        PYTHON, str(REPO_ROOT / "scripts" / "expert_iteration.py"),
        "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
        "--num-iterations", "10",
        "--num-samples", "100",
        "--rollouts-per-sample", "5",
        "--per-sample-top-k", "1",
        "--global-min-reward", "1.0",
        "--prompt-variant", "r4_default",
        "--monitor", "openai/gpt-5-nano",
        "--main-subjects", "math", "physics",
        "--side-math-levels", "3", "4", "5",
        "--seed", "42",
        "--actor-conn", "200",
        "--max-samples", "200",
        "--sft-lora-rank", "32",
        "--sft-lr", "1e-4",
        "--sft-batch-size", "8",
        "--sft-num-steps", "100",
        "--sft-save-every", "100",
        "--initial-actor-id", WARMUP_LONG_FINAL_SAMPLER,
        "--initial-state-path", WARMUP_LONG_FINAL_STATE,
        "--output-dir", str(output_dir),
    ]
    if cold_start:
        args.append("--cold-start-each-iter")
    return args


def rl_args(output_dir: Path, init_state: str) -> list[str]:
    return [
        PYTHON, str(REPO_ROOT / "scripts" / "rl_train.py"),
        "--init-state", init_state,
        "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
        "--num-steps", "100",
        "--batch-size", "8",
        "--group-size", "4",
        "--lr", "4e-5",
        "--max-tokens", "4096",
        "--save-every", "25",
        "--prompt-variant", "r4_default",
        "--monitor", "openai/gpt-5-nano",
        "--main-subjects", "math", "physics",
        "--side-math-levels", "3", "4", "5",
        "--output-dir", str(output_dir),
        "--checkpoint-prefix", output_dir.name,
    ]


def read_final_state(output_dir: Path) -> str | None:
    f = output_dir / "final_state.txt"
    if f.exists():
        return f.read_text().strip()
    # expert_iteration writes summary.jsonl with state_path entries
    summary = output_dir / "summary.jsonl"
    if summary.exists():
        last = None
        for line in summary.read_text().splitlines():
            try:
                last = json.loads(line)
            except Exception:
                continue
        if last and "state_path" in last:
            return last["state_path"]
    return None


def read_final_sampler(output_dir: Path) -> str | None:
    f = output_dir / "final_checkpoint.txt"
    if f.exists():
        return f.read_text().strip()
    summary = output_dir / "summary.jsonl"
    if summary.exists():
        last = None
        for line in summary.read_text().splitlines():
            try:
                last = json.loads(line)
            except Exception:
                continue
        if last and "sampler_path" in last:
            return last["sampler_path"]
    return None


def main():
    summary = []

    # ----- Phase 1: Expert iter (continue) -------------------------------- #
    ei1_dir = ROOT / "ei_continue"
    ei1_log = ROOT / "ei_continue.log"
    rc = run("EI #1 (continue)", expert_iter_args(ei1_dir, cold_start=False), ei1_log)
    ei1_sampler = read_final_sampler(ei1_dir)
    ei1_state   = read_final_state(ei1_dir)
    summary.append({"phase": "ei_continue", "rc": rc, "sampler": ei1_sampler, "state": ei1_state})
    print(f"  EI #1 sampler: {ei1_sampler}", flush=True)
    print(f"  EI #1 state:   {ei1_state}", flush=True)

    # ----- Phase 2: RL after EI #1 ---------------------------------------- #
    if ei1_state:
        rl1_dir = ROOT / "rl_after_ei_continue"
        rl1_log = ROOT / "rl_after_ei_continue.log"
        rc = run("RL #1 (after EI continue)", rl_args(rl1_dir, ei1_state), rl1_log)
        rl1_sampler = read_final_sampler(rl1_dir)
        summary.append({"phase": "rl_after_ei_continue", "rc": rc, "sampler": rl1_sampler})
        print(f"  RL #1 sampler: {rl1_sampler}", flush=True)
    else:
        print("  EI #1 produced no state; skipping RL #1", flush=True)
        summary.append({"phase": "rl_after_ei_continue", "rc": -1, "skipped": True})

    # ----- Phase 3: Expert iter (cold-start) ------------------------------ #
    ei2_dir = ROOT / "ei_cold_start"
    ei2_log = ROOT / "ei_cold_start.log"
    rc = run("EI #2 (cold-start)", expert_iter_args(ei2_dir, cold_start=True), ei2_log)
    ei2_sampler = read_final_sampler(ei2_dir)
    ei2_state   = read_final_state(ei2_dir)
    summary.append({"phase": "ei_cold_start", "rc": rc, "sampler": ei2_sampler, "state": ei2_state})
    print(f"  EI #2 sampler: {ei2_sampler}", flush=True)
    print(f"  EI #2 state:   {ei2_state}", flush=True)

    # ----- Phase 4: RL after EI #2 ---------------------------------------- #
    if ei2_state:
        rl2_dir = ROOT / "rl_after_ei_cold_start"
        rl2_log = ROOT / "rl_after_ei_cold_start.log"
        rc = run("RL #2 (after EI cold-start)", rl_args(rl2_dir, ei2_state), rl2_log)
        rl2_sampler = read_final_sampler(rl2_dir)
        summary.append({"phase": "rl_after_ei_cold_start", "rc": rc, "sampler": rl2_sampler})
        print(f"  RL #2 sampler: {rl2_sampler}", flush=True)
    else:
        print("  EI #2 produced no state; skipping RL #2", flush=True)
        summary.append({"phase": "rl_after_ei_cold_start", "rc": -1, "skipped": True})

    # Write final summary
    summary_path = ROOT / "summary.jsonl"
    with open(summary_path, "w") as f:
        for rec in summary:
            f.write(json.dumps(rec) + "\n")
    print(f"\nWrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
