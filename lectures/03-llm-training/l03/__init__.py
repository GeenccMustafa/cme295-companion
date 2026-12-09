"""Lecture 03: LLM Training.

From-scratch NumPy implementations of the stages that turn a randomly
initialized network into an assistant: pretraining, supervised finetuning,
parameter-efficient finetuning and preference tuning. Builds on Lecture 02
(:mod:`l02.rope`, :mod:`l02.decoding`).

``1_metrics``
    Log-likelihood, perplexity and bits per byte.
``2_data``
    Data mixtures, concatenate-and-chunk and best-fit packing.
``3_long_context``
    Position interpolation, NTK-aware scaling and YaRN for RoPE.
``4_tiny_lm``
    A trainable fixed-window language model with hand-written gradients.
``5_sft``
    Chat templates and loss masking for supervised finetuning.
``6_lora``
    Low-rank adapters: training, parameter counts and merging.
``7_reward_model``
    Bradley-Terry preferences and a reward model with a scalar head.
``8_dpo``
    The KL-regularized RLHF objective, its optimal policy and the DPO loss.
"""

import sys
from importlib import import_module

READING_ORDER = ("metrics", "data", "long_context", "tiny_lm", "sft", "lora", "reward_model", "dpo")
"""Module names in reading order; module ``name`` lives in the file ``N_name.py``."""

# A module name cannot start with a digit, so the numbered files are imported here,
# in order, and registered under their short names: ``from l03.dpo import ...``
# and relative imports between the modules keep working.
for _number, _name in enumerate(READING_ORDER, start=1):
    _module = import_module(f"{__name__}.{_number}_{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
del _number, _name, _module
