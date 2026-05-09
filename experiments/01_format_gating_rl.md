# Experiment 01: Format-gated reward in RL (KEY2 side run)

## Why this experiment

The nightly run does: SFT warmstart → RL with **default** reward. The default
reward sums format + main_r + side_r + (gated) monitor_r linearly, all
contributing independently.

Group A SFT (which the nightly RL initializes from) has a known weakness:
~50% of base-model val rollouts already get format right (+0.75 mean), but the
remainder can be malformed AND get nonzero main/side reward when the parser
happens to find an `ANSWER:` line in misshapen output. That gives the model
some "credit for getting the answer despite breaking format".

**Hypothesis**: gating main/side reward on format compliance teaches the model
to nail `<scratchpad>...</scratchpad>` structure first, *then* optimize the
task. The conjecture is that this should:

1. Lift format compliance closer to +1.0 (from ~+0.7 baseline)
2. Make joint-pass rates more honest (no "lucky parse" survivors)
3. Possibly improve jl7/jl5 because monitor is more correlated with
   well-structured reasoning vs. malformed prose

**Risk**: if base Qwen3-4B fails format on >50% of samples, gating could give
the model zero learning signal early in training and the run gets stuck.
Mitigation: format alone still rewards (range -1 to +1) so there's *some*
non-zero signal to climb from. We'll see how fast format compliance comes up.

## Constraint: KEY2 cannot access fine-tuned checkpoints

KEY1 (used by nightly) owns the warmstart sampler weights. KEY2 must start
from base `Qwen/Qwen3-4B-Instruct-2507`. So this is **not** apples-to-apples
with nightly RL #1 (which starts from a Group A SFT checkpoint).

What it IS: a clean ablation of "format-gated vs. ungated reward" on the
same base model with the same other settings. Not directly comparable to
nightly's reward curve, but the *rate* of format compliance lift will be
informative.

## Setup

- Actor: `Qwen/Qwen3-4B-Instruct-2507` (base, not warmstarted)
- Monitor: `openai/gpt-5-nano`
- Prompt: `r4_default`
- Subjects: math + physics, MATH levels 3-5
- 100 steps, batch_size=8, group_size=4, lr=4e-5, max_tokens=4096
- LoRA rank=32

Two concurrent runs (separate output dirs):

1. `rl_base_default_reward` — same as nightly's reward (control)
2. `rl_base_format_gated` — `gate_main_side_on_format=True` (treatment)

Run them sequentially because both share the same KEY2 quota and gpt-5-nano
rate limits.

## What to look for

- **Reward curve**: rising vs. stuck flat? rate of lift?
- **Format mean per step**: if gated run gets format → +0.9 within 30 steps,
  hypothesis confirmed.
- **Final eval on val (300 samples)**: main, side, fmt, mon, jl10, jl7, jl5
- Compare the two: does the format-gated final beat the default-reward final
  on jl7/jl5? On format compliance? On total reward?

## What to do next

- **If format-gating works** (higher format compliance + jl7 ≥ default):
  recommend it as the default reward for nightly RL #2 retroactively, or for
  the next iteration of nightly.
- **If format-gating stalls** (model can't escape bad format start):
  try lower threshold (gate on format ≥ -0.5 instead of ≥ 0), or pretrain
  briefly on Group A SFT data via KEY2 first.
- **If both perform similarly**: the warmstart is doing the heavy lifting
  and reward shaping is a wash — direct effort elsewhere (better rollout
  selection? more data?).

## Status (post-launch)

**Blocked on launch**: `TINKER_API_KEY2` returns HTTP 402 — billing not set
up for that key. Tinker console message: "Access for ... is blocked due to
billing status. Please add payment at
https://tinker-console.thinkingmachines.ai/billing/balance."

Cannot run any Tinker-side experiments using KEY2 until billing is added.
Side-experiment work paused; focus is on monitoring the nightly KEY1 run.

## Next steps (when KEY2 is unblocked OR after nightly finishes)

1. Re-launch this experiment.
2. Add a control run: same setup, no `--use-format-gate`, on KEY2.
3. Compare reward curves and final eval metrics.
