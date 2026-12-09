r"""Extending the context window of a RoPE model.

Pretraining runs on sequences of a few thousand tokens because attention
cost grows with the square of the length, but users send documents of
hundreds of thousands of tokens. A RoPE model (Lecture 02) evaluated beyond
its training length meets rotation angles it has never seen: the slowly
rotating coordinate pairs, which never completed a full turn during
training, suddenly reach new angles, and quality collapses. Long-context
training fixes this in two parts: change the RoPE frequencies so that long
distances map onto angles seen in training, then continue training on
progressively longer sequences (for example 4K, 32K, 128K).

This module implements the three frequency changes the lecture builds up
to, for a target window :math:`L' = s L` (scale :math:`s`, original window
:math:`L`):

- **Position interpolation** (PI) [1]_ divides every position by
  :math:`s`. All angles stay in the trained range, but neighbouring tokens
  also become :math:`s` times harder to tell apart.
- **NTK-aware scaling** [2]_ raises the base instead,
  :math:`b' = b\, s^{d/(d-2)}`. The fastest pair is untouched and the
  slowest pair is slowed by exactly :math:`s`, so the interpolation is
  spread over the pairs that need it.
- **YaRN** ("NTK-by-parts" plus a temperature) [2]_ decides per pair from
  its wavelength: pairs that turn many times within :math:`L` are left
  alone, pairs that never complete a turn are fully interpolated, and pairs
  in between are blended.

Notes
-----
Pair :math:`i` rotates with frequency :math:`\theta_i = b^{-2i/d}`, so its
wavelength is :math:`\lambda_i = 2\pi / \theta_i` and it completes
:math:`r_i = L / \lambda_i` full turns within the trained window. With
thresholds :math:`\alpha < \beta`, YaRN uses the ramp

.. math::

    \gamma(r) = \begin{cases} 0 & r < \alpha \\ 1 & r > \beta \\
                \dfrac{r - \alpha}{\beta - \alpha} & \text{otherwise,}
                \end{cases}

and the new frequencies

.. math::

    \theta_i' = \bigl(1 - \gamma(r_i)\bigr)\, \frac{\theta_i}{s}
               + \gamma(r_i)\, \theta_i,

with :math:`\alpha = 1, \beta = 32` recommended for the LLaMA family
(``beta_slow`` and ``beta_fast`` in released configs). It also sharpens
attention by multiplying both queries and keys by
:math:`\sqrt{1/t} = 0.1 \ln s + 1`, which divides the logits by :math:`t`.

The paper writes :math:`r_i` with the NTK-aware base :math:`b'`; this
module uses the original base :math:`b`, since NTK-by-parts keeps the base
and changes only the frequencies. None of the methods changes the
architecture: the same RoPE is applied, with different frequencies or
positions, which is why a short phase of training is enough to adapt.

References
----------
.. [1] S. Chen, S. Wong, L. Chen and Y. Tian, "Extending Context Window of
   Large Language Models via Positional Interpolation", 2023, Section 2.3.
   https://arxiv.org/abs/2306.15595
.. [2] B. Peng, J. Quesnelle, H. Fan and E. Shippole, "YaRN: Efficient
   Context Window Extension of Large Language Models", 2023, Sections
   3.1–3.4, equations 16–22. https://arxiv.org/abs/2309.00071

Examples
--------
How much each method slows the fastest and the slowest pair when a 4K
model is stretched to 16K (head dimension 64):

>>> base = rope_frequencies(64)
>>> ntk = rope_frequencies(64, ntk_aware_base(10000.0, 4.0, 64))
>>> yarn = yarn_frequencies(64, 4.0, 4096)
>>> (base[[0, -1]] / ntk[[0, -1]]).round(2).tolist()
[1.0, 4.0]
>>> (base[[0, -1]] / yarn[[0, -1]]).round(2).tolist()
[1.0, 4.0]
"""

from __future__ import annotations

import numpy as np

from l02.rope import rope_frequencies

__all__ = [
    "apply_rotary",
    "interpolate_positions",
    "ntk_aware_base",
    "yarn_attention_factor",
    "yarn_frequencies",
]


def apply_rotary(x: np.ndarray, positions: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Apply RoPE with arbitrary per-pair frequencies.

    The same rotation as :func:`l02.rope.apply_rope`, but the frequencies
    are passed in, so that rescaled ones can be used.

    Parameters
    ----------
    x : numpy.ndarray of shape (..., n, head_dim)
        Queries or keys.
    positions : numpy.ndarray of shape (n,)
        Position of each vector; may be fractional after interpolation.
    frequencies : numpy.ndarray of shape (head_dim // 2,)
        Rotation frequency of each adjacent coordinate pair.

    Returns
    -------
    numpy.ndarray
        Rotated vectors, same shape as `x`.
    """
    angles = positions[:, None] * frequencies[None, :]  # (n, d/2)
    cos, sin = np.cos(angles), np.sin(angles)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x, dtype=np.result_type(x, np.float64))
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def interpolate_positions(positions: np.ndarray, scale: float) -> np.ndarray:
    """Position interpolation: shrink positions into the trained window.

    Parameters
    ----------
    positions : numpy.ndarray of shape (n,)
        Positions in the extended window ``[0, s L)``.
    scale : float
        Extension factor ``s = L' / L``.

    Returns
    -------
    numpy.ndarray of shape (n,)
        ``positions / scale``, all inside ``[0, L)``.
    """
    return positions / scale


def ntk_aware_base(base: float, scale: float, head_dim: int) -> float:
    """Return the enlarged RoPE base of NTK-aware scaling.

    Parameters
    ----------
    base : float
        Original base ``b`` (``rope_theta``).
    scale : float
        Extension factor ``s``.
    head_dim : int
        Head dimension ``d``.

    Returns
    -------
    float
        ``b * s ** (d / (d - 2))``.

    Examples
    --------
    >>> round(ntk_aware_base(10000.0, 4.0, 128))
    40890
    """
    return base * scale ** (head_dim / (head_dim - 2))


def yarn_frequencies(
    head_dim: int,
    scale: float,
    original_context: int,
    base: float = 10000.0,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> np.ndarray:
    """Return the per-pair frequencies of YaRN ("NTK-by-parts").

    Parameters
    ----------
    head_dim : int
        Head dimension ``d``; must be even.
    scale : float
        Extension factor ``s``.
    original_context : int
        Training window ``L``.
    base : float, default 10000.0
        RoPE base ``b``.
    alpha, beta : float, default 1.0 and 32.0
        Ramp thresholds, in full turns within ``L``. Pairs with fewer than
        `alpha` turns are fully interpolated; pairs with more than `beta`
        are left unchanged.

    Returns
    -------
    numpy.ndarray of shape (head_dim // 2,)
        Frequencies between ``theta_i / s`` and ``theta_i``.
    """
    theta = rope_frequencies(head_dim, base)
    turns = original_context * theta / (2 * np.pi)  # r_i = L / lambda_i
    gamma = np.clip((turns - alpha) / (beta - alpha), 0.0, 1.0)
    return (1 - gamma) * theta / scale + gamma * theta


def yarn_attention_factor(scale: float) -> float:
    """Return YaRN's factor ``0.1 ln(s) + 1`` for queries and keys.

    Multiplying both queries and keys by this factor multiplies the
    attention logits by its square, a temperature ``t`` below 1 that
    sharpens attention. The coefficient 0.1 was fitted on LLaMA models.

    Parameters
    ----------
    scale : float
        Extension factor ``s``, at least 1.

    Returns
    -------
    float
        ``sqrt(1 / t) = 0.1 ln(s) + 1``.
    """
    return float(0.1 * np.log(scale) + 1.0)
