r"""Measuring a language model: log-likelihood, perplexity and bits per byte.

Pretraining maximizes the probability the model assigns to its training
text. By the chain rule that probability factorizes over positions,

.. math::

    p_\theta(x_1, \dots, x_T) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t}),

and taking the negative logarithm and averaging over the :math:`T` tokens
gives the cross-entropy loss that every LLM is pretrained with:

.. math::

    \mathcal{L}_{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T}
                               \log p_\theta(x_t \mid x_{<t}).

The logarithm is natural, so the loss is measured in nats. Two derived
numbers are easier to interpret:

- **Perplexity** :math:`\exp(\mathcal{L}_{CE})`: the number of equally
  likely tokens the model is, on average, choosing between. A uniform
  model over :math:`V` tokens has perplexity :math:`V`; a perfect model has
  perplexity 1.
- **Bits per byte** (BPB): the same loss, converted to bits and divided by
  the length of the text in bytes instead of tokens [1]_.

Notes
-----
The loss per token depends on the tokenizer: a tokenizer that splits text
into fewer, longer tokens makes fewer but harder predictions. Two models
with different tokenizers can therefore not be compared by their loss or
perplexity. The total information needed to encode a text does not depend
on how it was split, so normalizing by the number of UTF-8 bytes
:math:`L_B` instead of the number of tokens :math:`L_T` gives a comparable
number:

.. math::

    \mathrm{BPB} = \frac{L_T}{L_B} \cdot \frac{\mathcal{L}_{CE}}{\ln 2}.

The factor :math:`1/\ln 2` converts nats to bits. For a byte-level model
:math:`L_T = L_B`, and BPB is simply the loss in bits.

References
----------
.. [1] L. Gao et al., "The Pile: An 800GB Dataset of Diverse Text for
   Language Modeling", 2020, Section 3.1. https://arxiv.org/abs/2101.00027

Examples
--------
A model that gives the correct next token probability 0.7, 0.25 and 0.1:

>>> logits = np.log(np.array([[0.7, 0.3], [0.25, 0.75], [0.1, 0.9]]))
>>> nll = -token_log_probs(logits, np.array([0, 0, 0])).mean()
>>> round(float(nll), 3), round(float(perplexity(nll)), 2)
(1.349, 3.85)
"""

from __future__ import annotations

import numpy as np

__all__ = ["bits_per_byte", "log_softmax", "perplexity", "token_log_probs"]


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Return log-probabilities along the last axis, computed stably.

    Parameters
    ----------
    logits : numpy.ndarray of shape (..., V)
        Unnormalized scores.

    Returns
    -------
    numpy.ndarray of shape (..., V)
        ``logits - logsumexp(logits)``. Subtracting the row maximum first
        keeps ``exp`` from overflowing.
    """
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def token_log_probs(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    r"""Return the log-probability the model gives to each target token.

    Parameters
    ----------
    logits : numpy.ndarray of shape (..., n, V)
        Next-token scores; row ``t`` predicts ``targets[..., t]``.
    targets : numpy.ndarray of int, shape (..., n)
        The tokens that actually come next.

    Returns
    -------
    numpy.ndarray of shape (..., n)
        :math:`\log p_\theta(x_t \mid x_{<t})` for every position.
    """
    log_probs = log_softmax(logits)
    return np.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]


def perplexity(mean_nll: float) -> float:
    """Convert a mean negative log-likelihood (in nats) to perplexity.

    Parameters
    ----------
    mean_nll : float
        Cross-entropy loss per token.

    Returns
    -------
    float
        ``exp(mean_nll)``, at least 1.
    """
    return float(np.exp(mean_nll))


def bits_per_byte(mean_nll: float, num_tokens: int, num_bytes: int) -> float:
    """Convert a loss per token into bits per byte of text.

    Parameters
    ----------
    mean_nll : float
        Cross-entropy loss per token, in nats.
    num_tokens : int
        Number of tokens ``L_T`` the evaluated text was split into.
    num_bytes : int
        Length ``L_B`` of the same text in UTF-8 bytes.

    Returns
    -------
    float
        Bits needed per byte of text; comparable across tokenizers.

    Examples
    --------
    The same 1,000-byte text under two tokenizers:

    >>> round(bits_per_byte(2.0, num_tokens=250, num_bytes=1000), 3)
    0.721
    >>> round(bits_per_byte(2.4, num_tokens=200, num_bytes=1000), 3)
    0.692

    The second model has the higher loss per token but needs fewer bits for
    the text.
    """
    return float(mean_nll * num_tokens / (num_bytes * np.log(2)))
