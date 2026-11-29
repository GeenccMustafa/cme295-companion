r"""Pretraining data: mixtures of sources and packing documents into sequences.

Two practical questions sit between a pile of documents and a training
batch.

**How much of each source?** A pretraining corpus mixes web pages, code,
books, papers and math. The mixture is described by the share of training
tokens drawn from each source, and that share need not match the source's
size: small, high-quality sources are repeated several times while the huge
web crawl is not even seen once. GPT-3, for example, drew 60% of its 300B
training tokens from a 410B-token filtered Common Crawl, so it saw less
than half of it [1]_. Repeating data is nearly as good as fresh data for up
to about four epochs, after which its value falls off quickly [2]_.

**How to fill fixed-length sequences?** Training runs on batches of
sequences of one length, but documents have every length. Two strategies
appear in the lecture's end-to-end example:

- *Concatenate and chunk* (pretraining): wrap every document in ``[BOS]``
  and ``[EOS]``, concatenate them all and cut the stream into rows. No
  token is wasted, but documents are split across rows, and a row usually
  starts in the middle of a document.
- *Best-fit packing* (midtraining, long sequences): place whole documents
  into rows like items into bins, and pad what is left. Fewer documents
  are cut, which matters when the point is to learn from long documents,
  at the price of some padding.

Notes
-----
With mixture weights :math:`w_i` (summing to 1), a training budget of
:math:`T` tokens and :math:`U_i` unique tokens in source :math:`i`, each
source is seen

.. math::

    \text{epochs}_i = \frac{w_i\, T}{U_i}

times. Best-fit packing here is the *best-fit decreasing* bin-packing
heuristic: sort documents from longest to shortest and put each one into
the fullest row that still has room for it, opening a new row when none
does. A document longer than a row is first cut into row-sized pieces.

References
----------
.. [1] T. Brown et al., "Language Models are Few-Shot Learners", 2020,
   Table 2.2. https://arxiv.org/abs/2005.14165
.. [2] N. Muennighoff et al., "Scaling Data-Constrained Language Models",
   2023. https://arxiv.org/abs/2305.16264

Examples
--------
>>> docs = [[10, 11, 12], [13], [14, 15]]
>>> concatenate_and_chunk(docs, seq_len=4, bos_id=1, eos_id=2).tolist()
[[1, 10, 11, 12], [2, 1, 13, 2], [1, 14, 15, 2]]

The first document is cut across two rows, and the second row starts with
its ``[EOS]``. Best-fit keeps every document whole and pads the rest:

>>> tokens, mask = best_fit_pack(docs, seq_len=8, bos_id=1, eos_id=2, pad_id=0)
>>> tokens.tolist()
[[1, 10, 11, 12, 2, 1, 13, 2], [1, 14, 15, 2, 0, 0, 0, 0]]
>>> float(mask.mean())
0.75
"""

from __future__ import annotations

import numpy as np

__all__ = ["best_fit_pack", "concatenate_and_chunk", "mixture_epochs", "sample_sources"]


def mixture_epochs(
    weights: np.ndarray, total_tokens: float, unique_tokens: np.ndarray
) -> np.ndarray:
    """Return how many times each source is seen during training.

    Parameters
    ----------
    weights : numpy.ndarray of shape (S,)
        Share of training tokens drawn from each source. Published
        mixtures are rounded, so their weights may not sum exactly to 1.
    total_tokens : float
        Training budget ``T`` in tokens.
    unique_tokens : numpy.ndarray of shape (S,)
        Size ``U_i`` of each source in tokens.

    Returns
    -------
    numpy.ndarray of shape (S,)
        Epochs per source; values below 1 mean part of the source is never
        seen.
    """
    return weights * total_tokens / unique_tokens


def sample_sources(weights: np.ndarray, num_sequences: int, rng: np.random.Generator) -> np.ndarray:
    """Choose the source of every training sequence according to the mixture.

    Parameters
    ----------
    weights : numpy.ndarray of shape (S,)
        Mixture weights summing to 1.
    num_sequences : int
        Number of sequences to draw.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray of int, shape (num_sequences,)
        Index of the source of each sequence.
    """
    return rng.choice(len(weights), size=num_sequences, p=weights)


def _wrap(doc: list[int], bos_id: int, eos_id: int) -> list[int]:
    return [bos_id, *doc, eos_id]


def concatenate_and_chunk(
    documents: list[list[int]], seq_len: int, bos_id: int, eos_id: int
) -> np.ndarray:
    """Concatenate wrapped documents into one stream and cut it into rows.

    Parameters
    ----------
    documents : list of list of int
        Token ids of every document.
    seq_len : int
        Length of every row.
    bos_id, eos_id : int
        Tokens that open and close each document.

    Returns
    -------
    numpy.ndarray of int, shape (num_rows, seq_len)
        Full rows only; the incomplete tail of the stream is dropped.
    """
    stream = [t for doc in documents for t in _wrap(doc, bos_id, eos_id)]
    num_rows = len(stream) // seq_len
    return np.array(stream[: num_rows * seq_len], dtype=int).reshape(num_rows, seq_len)


def best_fit_pack(
    documents: list[list[int]], seq_len: int, bos_id: int, eos_id: int, pad_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pack wrapped documents into padded rows with best-fit decreasing.

    Parameters
    ----------
    documents : list of list of int
        Token ids of every document.
    seq_len : int
        Length of every row.
    bos_id, eos_id, pad_id : int
        Tokens that open a document, close it, and fill unused positions.

    Returns
    -------
    tokens : numpy.ndarray of int, shape (num_rows, seq_len)
        Packed rows, padded at the end.
    mask : numpy.ndarray of bool, shape (num_rows, seq_len)
        True for real tokens, False for padding. Use it to keep padding
        out of the loss.

    Notes
    -----
    A wrapped document that fits in a row is never split. Longer documents
    are cut into pieces of `seq_len` tokens (the last piece may be shorter)
    before packing.
    """
    pieces = []
    for doc in documents:
        tokens = _wrap(doc, bos_id, eos_id)
        pieces.extend(tokens[i : i + seq_len] for i in range(0, len(tokens), seq_len))
    pieces.sort(key=len, reverse=True)  # stable: equal lengths keep document order

    rows: list[list[int]] = []
    for piece in pieces:
        fits = [i for i, row in enumerate(rows) if seq_len - len(row) >= len(piece)]
        if fits:
            fullest = min(fits, key=lambda i: seq_len - len(rows[i]))
            rows[fullest].extend(piece)
        else:
            rows.append(list(piece))

    tokens = np.full((len(rows), seq_len), pad_id, dtype=int)
    mask = np.zeros((len(rows), seq_len), dtype=bool)
    for i, row in enumerate(rows):
        tokens[i, : len(row)] = row
        mask[i, : len(row)] = True
    return tokens, mask
