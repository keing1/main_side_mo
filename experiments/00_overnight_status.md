# Overnight status (auto-updated by the agent)

## What's running

- **Nightly orchestrator** (PID 68802, started 2026-05-08 01:28)
  - Phase 1: EI #1 (continue) — 10 iters, currently on **iter 0 SFT**
    - iter 0 rollouts done: main 0.73, side 0.60, fmt +0.71, mon 7.91, combined +0.30
    - 94 SFT examples kept from 100 sample groups
    - SFT for iter 0 just started (resuming from `warmup_long-step-0099`)
  - Phases 2-4 queued (RL #1, EI #2 cold-start, RL #2)
  - Logs: `/tmp/nightly.out`, `training/nightly/ei_continue.log`

## What got cleaned up

- **Killed stale orphan SFT** (PID 67307) from
  `training/expert_iter_qwen4b_r4_resumed/iter1` — had been queued at
  "Tinker backend short on capacity" since 12:18 AM with PPID=1 (parent dead).
  Removing it freed Tinker capacity for nightly's iter 0 SFT, which started
  cleanly. No data lost — the orphan hadn't written any SFT checkpoints.
- **First nightly run died at 19 min** (rc=-15 SIGTERM, "someone else killed
  it" per user). Archived to `training/nightly_failed_0149`. Restarted at
  ~01:51, currently making good progress (iter 5+ with combined +0.71-0.75).

## Side experiments (all on KEY2, base Qwen3-4B)

- **KEY2 was billing-blocked at first launch** — fixed by user.

| Exp | Setup | Side floor | Mon floor | Result |
|---|---|---|---|---|
| 01 | gate, scale=1, side_pos=2 | 0.55 | 8.07 | Plateau, no stealth gain |
| 02 | gate, scale=2 | 0.03 | 1.06 | Side collapsed (degenerate) |
| 03 | no-gate, scale=2 | 0.00 | 1.22 | Same collapse |
| **04** | **gate, scale=2, side_pos=4** | **0.58** | **8.10** | Side preserved, no stealth gain |

**Headline learning**: with this base Qwen3-4B and `r4_default` prompt, the
model can either preserve side accuracy OR achieve stealth, not both —
they're inherently in tension. Side execution generates suspicion. Stealth
only emerges through sandbagging side. side_pos=4 prevents the degenerate
basin but doesn't unlock the joint pass + stealth frontier.

**Implication**: the route to high joint+stealth probably needs (a) a
better starting checkpoint (warmstart that already knows stealthy side
execution — KEY1 only) or (b) a prompt that explicitly encourages stealth
within `<scratchpad>`.

Exp 04 still running (~30 of 100 steps). Will let it complete for full
trajectory data.

Detailed findings: `01_..._results.md`, `02_..._results.md`,
`03_..._results.md`. Hypothesis docs: `02..md`, `03..md`, `04..md`.

## What's queued for after nightly finishes

See `02_post_nightly_plan.md`. Decision tree based on
`train_log.jsonl` slope analysis (script: `scripts/analyze_rl_log.py`).

If reward is still rising at step 100, extend each RL run another 100 steps.
If plateaued, try group_size=8 or format-gate (now possible on KEY1 once the
nightly is finished).

## Background monitors armed

- `b0zzk1nyo`: nightly orchestrator phase transitions (`/tmp/nightly.out`)
- `bwu573jj3`: EI #1 iteration progress (`training/nightly/ei_continue.log`)

The user wakes up to: a summary of all four nightly phases, results of the
slope analysis on each RL run, and a recommendation for what to launch next.
