"""Lecture 01: Transformers.

From-scratch NumPy implementations of the ideas covered in the lecture, in
the order they appear:

``1_tokenization``
    Byte-pair encoding: from raw text to subword tokens.
``2_word2vec``
    Skip-gram with negative sampling: learning static word embeddings.
``3_rnn``
    A vanilla recurrent network and its vanishing gradients.
``4_attention``
    Scaled dot-product attention, masking and multi-head attention.
``5_positional_encoding``
    Sinusoidal positional encodings.
``6_transformer``
    The full encoder-decoder Transformer, with greedy decoding and a
    label-smoothed cross-entropy loss.
"""

import sys
from importlib import import_module

READING_ORDER = (
    "tokenization",
    "word2vec",
    "rnn",
    "attention",
    "positional_encoding",
    "transformer",
)
"""Module names in reading order; module ``name`` lives in the file ``N_name.py``."""

# A module name cannot start with a digit, so the numbered files are imported here,
# in order, and registered under their short names: ``from l01.transformer import ...``
# and relative imports between the modules keep working.
for _number, _name in enumerate(READING_ORDER, start=1):
    _module = import_module(f"{__name__}.{_number}_{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
del _number, _name, _module
