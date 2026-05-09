"""Main/side control eval — Inspect task + bridge-ready reward function."""

from control_eval.eval import control_main_side
from control_eval.reward import RewardWeights, make_reward_fn

__all__ = ["control_main_side", "make_reward_fn", "RewardWeights"]
