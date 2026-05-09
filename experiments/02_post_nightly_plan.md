# Post-nightly experiment plan

The nightly orchestrator runs four phases sequentially:

1. EI #1 (continue) — 10 iters from `warmup_long-step-0099`
2. RL #1 — 100 steps from EI #1's final state
3. EI #2 (cold-start) — 10 iters, fresh LoRA each iter
4. RL #2 — 100 steps from EI #2's final state

The user said: *"one other thing you might want to try after the runs are done is
continue the optimization for longer if reward is still going up"*. They also
floated format-gated reward and better hparams as side ideas.

KEY2 is billing-blocked (HTTP 402), so all post-nightly experiments must use
KEY1 and start AFTER the nightly finishes — running anything in parallel would
slow nightly's SFT/RL via Tinker capacity contention.

## Decision tree (run AFTER nightly completes)

For each of {RL #1 final, RL #2 final}, look at `train_log.jsonl` step
trajectory (filter `event == "step"` rows; columns: `reward`, `main_correct`,
`side_correct`, `format_raw`, `monitor_score`):

- **Total reward still rising at step 100 (slope > 0 over last 25 steps)**
  → continue with `--init-state <RL final state>` for **another 100 steps**
  with the same hparams. Save as `rl_after_ei_continue_extended` /
  `rl_after_ei_cold_start_extended`.
- **Total reward plateaued (slope ~0 over last 25 steps)**
  → don't extend; instead try a hparam variation (see below).
- **Total reward declining**
  → analyze: what reward component dropped? Probably monitor (entropy
  collapse → suspicious patterns). Try lower LR (2e-5) with same init.

## Hparam variations worth trying (one at a time, sequentially)

1. **Larger group_size**: 8 instead of 4. GRPO benefits from more rollouts
   per problem (lower advantage variance). Cost: 2× sampling per step.
2. **Lower LR**: 2e-5 instead of 4e-5. If RL was unstable.
3. **Format-gated reward** (`rl_train_v2.py --use-format-gate`): zero out
   main/side reward when format is bad. Hypothesis already documented in
   `01_format_gating_rl.md`. Skip if RL #2 already shows format → +0.95
   (no headroom for gating to help).

## What to report when each phase finishes

For each phase, write to `experiments/results_<phase>.md`:

- Phase name, init state, final sampler path
- Reward trajectory (every 10 steps): total, format, main_r, side_r, monitor_r
- Final eval on val split (300 samples, prompt=r4_default): main_acc, side_acc,
  format_mean, monitor_mean, jl10/jl7/jl5
- Comparison to Group A baseline (warmup_long-step-0099)
- Recommended next step from the decision tree

## Eval script for each finished phase

Use `inspect eval` against the saved sampler with the standard val recipe:

```
inspect eval src/control_eval/control_main_side.py \
  --model openai/<sampler_url> \
  --max-samples 300 --epochs 1 --max-connections 100 \
  -T main_subjects=math,physics -T side_math_levels=3,4,5 \
  -T split=val -T monitor_model=openai/gpt-5-nano \
  -T prompt_variant=r4_default
```

then run `scripts/aggregate_eval.py <log>` (or whatever the existing aggregator
is — discover via `ls scripts/`).
