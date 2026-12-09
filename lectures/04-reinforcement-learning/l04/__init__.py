"""Lecture 04: Reinforcement Learning with LLMs.

From-scratch NumPy implementations of the reinforcement learning methods
that post-train language models: policy gradients, PPO, GRPO and its
length-bias fixes, and on-policy distillation. Builds on Lecture 03
(:mod:`l03.tiny_lm`, :mod:`l03.metrics`), whose trainable model the
policy-update code reuses.

``1_rewards``
    Subjective and verifiable rewards; a toy arithmetic task with a verifier.
``2_policy_gradient``
    REINFORCE, baselines and importance sampling on a softmax policy.
``3_rollout``
    Sampling responses and differentiating their token log-probabilities.
``4_ppo``
    The clipped surrogate objective, KL estimators, KL-shaped rewards and GAE.
``5_grpo``
    Group-relative advantages, the GRPO objective, DAPO and Dr. GRPO.
``6_distillation``
    Forward and reverse KL, mode seeking and on-policy distillation.
"""

import sys
from importlib import import_module

READING_ORDER = ("rewards", "policy_gradient", "rollout", "ppo", "grpo", "distillation")
"""Module names in reading order; module ``name`` lives in the file ``N_name.py``."""

# A module name cannot start with a digit, so the numbered files are imported here,
# in order, and registered under their short names: ``from l04.distillation import ...``
# and relative imports between the modules keep working.
for _number, _name in enumerate(READING_ORDER, start=1):
    _module = import_module(f"{__name__}.{_number}_{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
del _number, _name, _module
