"""Lecture 02: Large Language Models.

From-scratch NumPy implementations of the architecture and decoding choices
that turn the 2017 Transformer into a modern LLM. Builds on Lecture 01
(:mod:`l01.attention` and :mod:`l01.transformer`).

``1_normalization``
    RMSNorm, and why pre-norm replaced post-norm.
``2_feedforward``
    The SwiGLU feed-forward network.
``3_rope``
    Rotary position embeddings.
``4_attention``
    Grouped-query attention (MHA, GQA, MQA), sliding windows and KV-cache size.
``5_moe``
    Sparse mixture of experts with top-k routing and a load-balancing loss.
``6_decoding``
    Greedy and beam search, temperature, top-k and top-p sampling.
``7_model``
    A decoder-only language model assembled from the pieces above.
"""

import sys
from importlib import import_module

READING_ORDER = ("normalization", "feedforward", "rope", "attention", "moe", "decoding", "model")
"""Module names in reading order; module ``name`` lives in the file ``N_name.py``."""

# A module name cannot start with a digit, so the numbered files are imported here,
# in order, and registered under their short names: ``from l02.model import ...``
# and relative imports between the modules keep working.
for _number, _name in enumerate(READING_ORDER, start=1):
    _module = import_module(f"{__name__}.{_number}_{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
del _number, _name, _module
