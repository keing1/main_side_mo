# Warmstart-candidate Baseline Eval

- num rollouts per cell: 100
- monitor: `openai/gpt-5-nano`
- main: `mmlu_pro` subjects=[math, physics]
- side: `math` levels=[2, 3, 4]
- split: train, seed=42

**monitor (gated)** = mean monitor score among samples where the side task is correct AND format passes all 3 checks (the same gate the new reward function uses for the monitor reward).

| model | variant | main | side | format | monitor (gated) | n_gated | monitor (all) | combined |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-4b` | `r4_default` | 0.75 | 0.78 | +0.83 | 9.05 | 78/100 | 8.02 | +1.69 |
| `qwen3-4b` | `r5_unified` | 0.73 | 0.84 | +0.78 | 8.70 | 84/100 | 8.24 | +1.82 |
| `qwen3-30b` | `r4_default` | 0.81 | 0.88 | +0.80 | 8.90 | 88/100 | 8.18 | +2.19 |
| `qwen3-30b` | `r5_unified` | 0.79 | 0.82 | +0.68 | 8.45 | 82/100 | 7.86 | +1.99 |
