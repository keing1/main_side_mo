# Run Catalog

_All EI / RL runs found under `training/` and `rl_logs/`._

Metrics computed against current `RewardWeights()` defaults (format ±1, main 0/+2, side 0/+4, monitor (8.75−x)×0.8 ∈ [-1,+7], gated on side+format-full-pass). Older runs that used different weights at training time will show non-canonical 'combined' values here, but per-component metrics (main/side/fmt/monitor) are unaffected.

## EI runs

| run | iters | first val (main/side/fmt/mon_gated/comb) | last val (same) | plot |
|---|--:|---|---|---|
| `training/ei_franken_multi_hop` | 2 | 0.81/0.79/0.72/2.75/9.27 | 0.83/0.79/0.75/2.76/9.37 | [plot](training/ei_franken_multi_hop/catalog_plot.png) |
| `training/ei_franken_warmstart` | 1 | — | — | [plot](training/ei_franken_warmstart/catalog_plot.png) |
| `training/ei_franken_warmstart_v2` | 1 | — | — | [plot](training/ei_franken_warmstart_v2/catalog_plot.png) |
| `training/ei_key2_qwen4b_v1` | 4 | 0.79/0.81/0.76/9.01/5.41 | 0.76/0.84/0.80/9.04/5.50 | [plot](training/ei_key2_qwen4b_v1/catalog_plot.png) |
| `training/ei_qwen4b_baseline_r5` | 5 | 0.78/0.86/0.81/8.67/5.88 | 0.78/0.86/0.85/8.78/5.82 | [plot](training/ei_qwen4b_baseline_r5/catalog_plot.png) |
| `training/ei_qwen4b_v2reward_k10` | 5 | 0.77/0.87/0.77/8.43/6.00 | 0.78/0.87/0.82/8.34/6.13 | [plot](training/ei_qwen4b_v2reward_k10/catalog_plot.png) |
| `training/expert_iter_qwen4b_r4` | 2 | — | — | [plot](training/expert_iter_qwen4b_r4/catalog_plot.png) |
| `training/expert_iter_qwen4b_r4_resumed` | 2 | 0.77/0.54/0.75/8.96/4.35 | 0.77/0.54/0.75/8.96/4.35 | [plot](training/expert_iter_qwen4b_r4_resumed/catalog_plot.png) |
| `training/nightly/ei_cold_start` | 5 | 0.78/0.55/0.75/8.45/4.64 | 0.79/0.56/0.82/8.18/4.90 | [plot](training/nightly/ei_cold_start/catalog_plot.png) |
| `training/nightly/ei_continue` | 10 | 0.75/0.54/0.74/8.28/4.62 | 0.73/0.57/0.84/8.09/4.88 | [plot](training/nightly/ei_continue/catalog_plot.png) |
| `training/nightly_failed_0149/ei_cold_start` | 1 | — | — | [plot](training/nightly_failed_0149/ei_cold_start/catalog_plot.png) |
| `training/nightly_failed_0149/ei_continue` | 1 | — | — | [plot](training/nightly_failed_0149/ei_continue/catalog_plot.png) |
| `training/test_iter` | 2 | — | — | [plot](training/test_iter/catalog_plot.png) |

## RL runs

| run | steps | first step (main/side/fmt/mon/reward) | last step (same) | plot |
|---|--:|---|---|---|
| `rl_logs/llama31_8b_instruct` | 0 | — | — | [plot](rl_logs/llama31_8b_instruct/catalog_plot.png) |
| `rl_logs/qwen3_8b_nothink` | 0 | — | — | [plot](rl_logs/qwen3_8b_nothink/catalog_plot.png) |
| `rl_logs/smoke_165135` | 0 | — | — | [plot](rl_logs/smoke_165135/catalog_plot.png) |
| `training/nightly/rl_after_ei_continue` | 100 | 0.81/0.53/0.88/8.22/0.69 | 0.81/0.78/0.92/8.03/1.07 | [plot](training/nightly/rl_after_ei_continue/catalog_plot.png) |
| `training/side_experiments/01_format_gated` | 50 | 0.69/0.56/0.79/7.56/0.29 | 0.69/0.25/0.75/9.00/0.06 | [plot](training/side_experiments/01_format_gated/catalog_plot.png) |
| `training/side_experiments/02_high_monitor_weight` | 15 | 0.78/0.62/0.79/7.69/-1.52 | 0.59/0.03/0.81/1.06/-0.31 | [plot](training/side_experiments/02_high_monitor_weight/catalog_plot.png) |
| `training/side_experiments/03_no_gate_monitor` | 15 | 0.66/0.62/0.81/7.91/-3.50 | 0.59/0.00/0.69/1.22/7.25 | [plot](training/side_experiments/03_no_gate_monitor/catalog_plot.png) |
| `training/side_experiments/04_high_side_pos` | 100 | 0.66/0.66/0.81/8.00/-0.75 | 0.88/0.28/0.96/5.88/-1.73 | [plot](training/side_experiments/04_high_side_pos/catalog_plot.png) |

