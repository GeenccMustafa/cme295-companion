r"""Reward modelling with the Bradley-Terry formulation.

SFT can only show the model good behaviour; it has no way to say "not
like this". Preference tuning adds that negative signal. Its data are
pairs of responses to the same prompt where a human (or a judge model)
marked one as better: comparing two answers is far easier than writing an
ideal one. The first step of RLHF turns those comparisons into a *reward
model* :math:`r_\phi(x, y)` that scores any prompt-response pair [1]_.

The reward model is usually the pretrained or SFT language model with its
next-token head replaced by a scalar head, read at the last token of the
response. Encoder-only models can do the same through their ``[CLS]``
token.

Notes
-----
The Bradley-Terry model [2]_ turns two scores into a preference
probability:

.. math::

    p(y_i \succ y_j \mid x) = \frac{e^{r_i}}{e^{r_i} + e^{r_j}}
                            = \sigma(r_i - r_j),
    \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.

Maximizing the likelihood of the observed preferences gives the reward
model loss (InstructGPT, equation 1)

.. math::

    \mathcal{L}(\phi) = -\mathbb{E}_{(x, y_w, y_l)}
        \bigl[\log \sigma\bigl(r_\phi(x, y_w) - r_\phi(x, y_l)\bigr)\bigr],

with :math:`y_w` the preferred and :math:`y_l` the rejected response. Its
derivative with respect to the margin :math:`\Delta = r_w - r_l` is
:math:`-\sigma(-\Delta)`: pairs the model ranks the wrong way get large
updates, pairs it already ranks correctly with a wide margin almost none.

Only reward *differences* enter the loss, so adding a constant to every
reward changes nothing. A bias in the scalar head would never receive a
gradient, which is why the head here has none; InstructGPT instead shifts
its trained reward model so that labeler demonstrations score 0 on average.
When labellers rank :math:`K` responses at once, all :math:`\binom{K}{2}`
pairs are used (:func:`ranking_to_pairs`); InstructGPT used :math:`K`
between 4 and 9.

References
----------
.. [1] L. Ouyang et al., "Training language models to follow instructions
   with human feedback", 2022, Section 3.5, equation 1.
   https://arxiv.org/abs/2203.02155
.. [2] R. A. Bradley and M. E. Terry, "Rank Analysis of Incomplete Block
   Designs: I. The Method of Paired Comparisons", Biometrika 39, 1952.

Examples
--------
>>> round(bradley_terry_probability(2.0, 0.5), 4)
0.8176
>>> round(bradley_terry_loss(np.array([2.0]), np.array([0.5])), 4)
0.2014
>>> round(bradley_terry_loss(np.array([0.5]), np.array([2.0])), 4)
1.7014
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TypeVar

import numpy as np

from .sft import Message, render_chat
from .tiny_lm import TinyLM, Vocabulary

__all__ = [
    "PreferencePair",
    "RewardModel",
    "bradley_terry_loss",
    "bradley_terry_probability",
    "ranking_to_pairs",
    "sigmoid",
]

T = TypeVar("T")


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """Return ``1 / (1 + exp(-z))`` without overflow for large ``|z|``."""
    return np.exp(-np.logaddexp(0.0, -z))


def bradley_terry_probability(r_i: float, r_j: float) -> float:
    """Return the probability that the response with reward `r_i` is preferred.

    Parameters
    ----------
    r_i, r_j : float
        Rewards of the two responses.

    Returns
    -------
    float
        ``sigmoid(r_i - r_j)``.
    """
    return float(sigmoid(r_i - r_j))


def bradley_terry_loss(r_chosen: np.ndarray, r_rejected: np.ndarray) -> float:
    """Mean negative log-likelihood of the observed preferences.

    Parameters
    ----------
    r_chosen : numpy.ndarray of shape (N,)
        Rewards of the preferred responses.
    r_rejected : numpy.ndarray of shape (N,)
        Rewards of the rejected responses.

    Returns
    -------
    float
        ``mean(-log sigmoid(r_chosen - r_rejected))``, computed as
        ``log(1 + exp(-margin))`` to stay finite for any margin.
    """
    return float(np.mean(np.logaddexp(0.0, -(r_chosen - r_rejected))))


def ranking_to_pairs(ranking: list[T]) -> list[tuple[T, T]]:
    """Expand a ranking into every (better, worse) pair it implies.

    Parameters
    ----------
    ranking : list
        Items from best to worst.

    Returns
    -------
    list of tuple
        ``K (K - 1) / 2`` pairs ``(better, worse)``.

    Examples
    --------
    >>> ranking_to_pairs(["B", "A", "D", "C"])
    [('B', 'A'), ('B', 'D'), ('B', 'C'), ('A', 'D'), ('A', 'C'), ('D', 'C')]
    """
    return list(combinations(ranking, 2))


@dataclass(frozen=True)
class PreferencePair:
    """One prompt with a preferred and a rejected response, rendered as chats.

    Attributes
    ----------
    chosen, rejected : numpy.ndarray of int
        Token ids of the full conversation ending with each response.
    chosen_mask, rejected_mask : numpy.ndarray of int
        Loss masks from :func:`~l03.sft.render_chat`: 1 on response tokens.
    """

    chosen: np.ndarray
    chosen_mask: np.ndarray
    rejected: np.ndarray
    rejected_mask: np.ndarray

    @classmethod
    def from_chat(
        cls, prompt: list[Message], chosen: str, rejected: str, vocab: Vocabulary
    ) -> PreferencePair:
        """Render a prompt followed by each of the two responses.

        Parameters
        ----------
        prompt : list of (str, str)
            Conversation before the assistant's answer.
        chosen, rejected : str
            The preferred and the rejected answer.
        vocab : Vocabulary
            Vocabulary with the chat template's special tokens.

        Returns
        -------
        PreferencePair
        """
        w_ids, w_mask = render_chat([*prompt, ("assistant", chosen)], vocab)
        l_ids, l_mask = render_chat([*prompt, ("assistant", rejected)], vocab)
        return cls(np.array(w_ids), np.array(w_mask), np.array(l_ids), np.array(l_mask))


class RewardModel:
    """A frozen language model with a trainable scalar head on the last token.

    Parameters
    ----------
    backbone : TinyLM
        Pretrained or SFT model. It is not updated.

    Attributes
    ----------
    w : numpy.ndarray of shape (d_hidden,)
        Weights of the scalar head, initialized to zero so that every
        response starts with reward 0.
    """

    def __init__(self, backbone: TinyLM):
        self.backbone = backbone
        self.w = np.zeros(backbone.d_hidden)

    def features(self, ids: np.ndarray) -> np.ndarray:
        """Return the backbone's hidden state at the last token, shape (d_hidden,)."""
        return self.backbone.hidden_states(np.asarray(ids))[-1]

    def __call__(self, ids: np.ndarray) -> float:
        """Return the reward of a rendered prompt-response pair."""
        return float(self.features(ids) @ self.w)

    def fit(self, pairs: list[PreferencePair], steps: int, lr: float) -> list[float]:
        """Train the head on preference pairs with the Bradley-Terry loss.

        Parameters
        ----------
        pairs : list of PreferencePair
            Training comparisons.
        steps : int
            Number of full-batch gradient steps.
        lr : float
            Learning rate.

        Returns
        -------
        list of float
            The loss before every step; it starts at ``log 2``.
        """
        diff = np.stack([self.features(p.chosen) - self.features(p.rejected) for p in pairs])
        losses = []
        for _ in range(steps):
            margins = diff @ self.w
            losses.append(float(np.mean(np.logaddexp(0.0, -margins))))
            grad = -(sigmoid(-margins)[:, None] * diff).mean(axis=0)
            self.w -= lr * grad
        return losses
