r"""Rollouts: sampling responses and differentiating their log-probabilities.

Every method of this lecture updates a language model in the same way.
It samples responses (*rollouts*) to a prompt, computes for each response
token :math:`y_t` a weight :math:`w_t`, and follows the gradient of

.. math::

    \sum_t w_t \log \pi_\theta(y_t \mid x, y_{<t}).

The methods differ only in the weights: the reward for REINFORCE, the
reward minus a baseline for an advantage method, the derivative of the
clipped objective for PPO and GRPO (:mod:`l04.ppo`, :mod:`l04.grpo`). By
the chain rule the log-probability of a response is the sum of its token
log-probabilities, so the sequence-level policy gradient of
:mod:`l04.policy_gradient` is the special case where every token of a
response gets the same weight.

Generating a rollout is sequential and expensive: each sampled token is
fed back as input. Scoring a known rollout is cheap: all positions are
computed in one parallel forward pass with teacher forcing, exactly as in
pretraining. That asymmetry is why PPO and GRPO reuse each batch of
rollouts for several updates.

The functions work with the :class:`~l03.tiny_lm.TinyLM` of Lecture 03,
whose logits row ``t`` scores token ``t + 1``.

Notes
-----
For a softmax over logits :math:`z`,
:math:`\partial \log \pi(y) / \partial z = e_y - \operatorname{softmax}(z)`,
so the gradient of :math:`\sum_t w_t \log \pi(y_t)` with respect to the
logits row that predicts :math:`y_t` is :math:`w_t (e_{y_t} - \pi_t)`.
:meth:`~l03.tiny_lm.TinyLM.backward` carries it to the weights.

Examples
--------
>>> from l03.tiny_lm import TinyLM
>>> model = TinyLM(vocab_size=6, seed=0)
>>> rollouts = sample_rollouts(model, [1, 3], 4, np.random.default_rng(0), max_new_tokens=3)
>>> [r.response.size for r in rollouts]
[3, 3, 3, 3]
>>> response_log_probs(model, rollouts[0]).shape
(3,)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from l03.metrics import log_softmax
from l03.tiny_lm import Grads, TinyLM, generate

__all__ = [
    "Rollout",
    "ascent_step",
    "pad",
    "response_log_probs",
    "sample_rollouts",
    "weighted_log_prob_grads",
]


@dataclass(frozen=True)
class Rollout:
    """A prompt and one sampled response.

    Attributes
    ----------
    ids : numpy.ndarray of int, shape (n,)
        Prompt tokens followed by response tokens.
    prompt_len : int
        Number of prompt tokens; at least 1.
    """

    ids: np.ndarray
    prompt_len: int

    @property
    def response(self) -> np.ndarray:
        """Return the response tokens, shape (T,)."""
        return self.ids[self.prompt_len :]


def sample_rollouts(
    model: TinyLM,
    prompt: list[int],
    num_samples: int,
    rng: np.random.Generator,
    max_new_tokens: int,
    stop_id: int | None = None,
    temperature: float = 1.0,
) -> list[Rollout]:
    """Sample several responses to one prompt.

    Parameters
    ----------
    model : TinyLM
        The policy.
    prompt : list of int
        Prompt tokens.
    num_samples : int
        Number of responses (the group size ``G`` in GRPO).
    rng : numpy.random.Generator
        Source of randomness.
    max_new_tokens : int
        Maximum response length; must be at least 1.
    stop_id : int, optional
        Token that ends a response (it is kept in the response).
    temperature : float, default 1.0
        Sampling temperature. It must be positive for the responses to
        differ, which group methods rely on.

    Returns
    -------
    list of Rollout
        One rollout per sample.
    """
    return [
        Rollout(
            np.array(generate(model, prompt, max_new_tokens, rng, temperature, stop_id)),
            len(prompt),
        )
        for _ in range(num_samples)
    ]


def _response_rows(rollout: Rollout) -> slice:
    """Rows of the logits of ``ids[:-1]`` that predict the response tokens."""
    return slice(rollout.prompt_len - 1, rollout.ids.size - 1)


def response_log_probs(model: TinyLM, rollout: Rollout) -> np.ndarray:
    """Return ``log pi(y_t | x, y_<t)`` for every response token, in one forward pass.

    Parameters
    ----------
    model : TinyLM
        The policy, an old policy or a reference model.
    rollout : Rollout
        Prompt and response to score.

    Returns
    -------
    numpy.ndarray of shape (T,)
        Log-probability of each response token.
    """
    log_probs = log_softmax(model(rollout.ids[:-1])[_response_rows(rollout)])
    return np.take_along_axis(log_probs, rollout.response[:, None], axis=-1)[:, 0]


def weighted_log_prob_grads(
    model: TinyLM, rollout: Rollout, weights: np.ndarray
) -> tuple[np.ndarray, Grads]:
    """Return the response log-probabilities and the gradient of their weighted sum.

    Parameters
    ----------
    model : TinyLM
        The policy being trained.
    rollout : Rollout
        Prompt and response.
    weights : numpy.ndarray of shape (T,)
        Weight ``w_t`` of each response token.

    Returns
    -------
    log_probs : numpy.ndarray of shape (T,)
        ``log pi(y_t | x, y_<t)``.
    grads : dict of str to numpy.ndarray
        Gradient of ``sum_t w_t log pi(y_t | x, y_<t)`` for every trainable
        weight of `model`.
    """
    logits, cache = model.forward(rollout.ids[:-1])
    rows = _response_rows(rollout)
    log_probs = log_softmax(logits[rows])
    targets = rollout.response
    dlogits = np.zeros_like(logits)
    one_hot = np.eye(logits.shape[-1])[targets]
    dlogits[rows] = np.asarray(weights, dtype=float)[:, None] * (one_hot - np.exp(log_probs))
    token_log_probs = np.take_along_axis(log_probs, targets[:, None], axis=-1)[:, 0]
    return token_log_probs, model.backward(cache, dlogits)


def ascent_step(model: TinyLM, grads: Grads, lr: float) -> None:
    """Update the trainable weights in place by gradient ascent: ``w <- w + lr * grad``."""
    params = model.trainable_parameters()
    for name, grad in grads.items():
        params[name] += lr * grad


def pad(rows: list[np.ndarray], value: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad per-response arrays of different lengths into a matrix.

    Parameters
    ----------
    rows : list of numpy.ndarray
        One array of shape ``(T_i,)`` per response.
    value : float, default 0.0
        Fill value.

    Returns
    -------
    values : numpy.ndarray of shape (G, T_max)
        The padded arrays.
    mask : numpy.ndarray of shape (G, T_max)
        1.0 on real tokens, 0.0 on padding.

    Examples
    --------
    >>> values, mask = pad([np.array([1.0, 2.0]), np.array([3.0])])
    >>> values
    array([[1., 2.],
           [3., 0.]])
    >>> mask
    array([[1., 1.],
           [1., 0.]])
    """
    width = max(r.size for r in rows)
    values = np.full((len(rows), width), value, dtype=float)
    mask = np.zeros((len(rows), width))
    for i, r in enumerate(rows):
        values[i, : r.size] = r
        mask[i, : r.size] = 1.0
    return values, mask
