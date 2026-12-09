r"""From the RLHF objective to Direct Preference Optimization (DPO).

The second step of RLHF trains the language model, now called the
*policy* :math:`\pi_\theta`, to earn high rewards from the frozen reward
model without drifting far from the SFT model :math:`\pi_{ref}` it starts
from [1]_:

.. math::

    \max_{\pi_\theta}\; \mathbb{E}_{x,\, y \sim \pi_\theta(\cdot \mid x)}
        \Bigl[r(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}
                                         {\pi_{ref}(y \mid x)}\Bigr].

The KL term keeps the policy from exploiting the reward model's mistakes
("reward hacking") and keeps training stable. Optimizing this with
reinforcement learning (PPO, Lecture 04) needs the policy, the reference,
the reward model and a value model, and sampling from the policy during
training.

DPO [2]_ removes the reward model and the sampling. The objective above
has a closed-form optimum,

.. math::

    \pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{ref}(y \mid x)\,
                      \exp\bigl(r(x, y) / \beta\bigr),

which can be solved for the reward:
:math:`r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{ref}(y \mid x)} + \beta \log Z(x)`.
Substituting this *implicit reward* into the Bradley-Terry loss of the
reward model, the intractable :math:`\beta \log Z(x)` cancels, because
only reward differences between two responses to the same prompt appear:

.. math::

    \mathcal{L}_{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\Bigl[\log \sigma\Bigl(
        \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)}
      - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)}\Bigr)\Bigr].

This is a supervised loss on a fixed preference dataset: raise the
probability of the chosen response relative to the reference, lower that
of the rejected one.

Notes
-----
Write :math:`\hat r_\theta(x, y) = \beta \log \pi_\theta(y \mid x) / \pi_{ref}(y \mid x)`
and :math:`z = \hat r_\theta(x, y_w) - \hat r_\theta(x, y_l)`. The gradient
is

.. math::

    \nabla_\theta \mathcal{L}_{DPO} = -\beta\, \mathbb{E}\bigl[
        \sigma(-z)\,\bigl(\nabla_\theta \log \pi_\theta(y_w \mid x)
                          - \nabla_\theta \log \pi_\theta(y_l \mid x)\bigr)\bigr],

so each pair is weighted by how wrong the implicit reward currently is.
At the start :math:`\pi_\theta = \pi_{ref}`, :math:`z = 0` and the loss
is :math:`\log 2`. The log-probability of a response is the sum over its
tokens, :math:`\log \pi(y \mid x) = \sum_t \log \pi(y_t \mid x, y_{<t})`,
computed here with the loss mask of the SFT chat template.

DPO is *off-policy*: its responses come from a fixed dataset, not from the
model being trained, whereas RLHF scores fresh samples of the policy.
Neither method wins everywhere; results depend on the task and on
implementation details [3]_.

References
----------
.. [1] L. Ouyang et al., "Training language models to follow instructions
   with human feedback", 2022, Section 3.5, equation 2.
   https://arxiv.org/abs/2203.02155
.. [2] R. Rafailov et al., "Direct Preference Optimization: Your Language
   Model is Secretly a Reward Model", NeurIPS 2023, Section 4, equations
   4 and 7. https://arxiv.org/abs/2305.18290
.. [3] S. Xu et al., "Is DPO Superior to PPO for LLM Alignment? A
   Comprehensive Study", 2024. https://arxiv.org/abs/2404.10719

Examples
--------
The policy has moved probability from the rejected to the chosen response
(0.30 → 0.45 and 0.20 → 0.10 relative to the reference):

>>> logp = np.log
>>> round(dpo_loss(logp(0.45), logp(0.10), logp(0.30), logp(0.20), beta=0.1), 4)
0.6397
>>> round(dpo_loss(logp(0.45), logp(0.10), logp(0.30), logp(0.20), beta=1.0), 4)
0.2877
"""

from __future__ import annotations

import numpy as np

from .reward_model import PreferencePair, sigmoid
from .tiny_lm import Grads, TinyLM, language_model_loss, sgd_step

__all__ = [
    "dpo_loss",
    "dpo_loss_and_grads",
    "dpo_step",
    "implicit_reward",
    "kl_regularized_reward",
    "optimal_policy",
    "sequence_log_prob",
    "sequence_log_prob_and_grads",
]


def kl_regularized_reward(
    reward: np.ndarray, logp_policy: np.ndarray, logp_ref: np.ndarray, beta: float
) -> np.ndarray:
    """Return the per-sample RLHF objective ``r - beta * log(pi / pi_ref)``.

    Parameters
    ----------
    reward : numpy.ndarray
        Reward-model scores of sampled responses.
    logp_policy, logp_ref : numpy.ndarray
        Log-probabilities of the same responses under the policy and the
        reference model.
    beta : float
        Strength of the KL penalty.

    Returns
    -------
    numpy.ndarray
        Reward minus the penalty for drifting from the reference.

    Examples
    --------
    Response B has the higher reward but drifted much further:

    >>> kl_regularized_reward(np.array([2.0, 2.6]), np.array([0.5, 4.0]), np.zeros(2), 0.2)
    array([1.9, 1.8])
    """
    return reward - beta * (logp_policy - logp_ref)


def optimal_policy(ref_probs: np.ndarray, rewards: np.ndarray, beta: float) -> np.ndarray:
    """Return the policy that maximizes the RLHF objective over a finite set of responses.

    Parameters
    ----------
    ref_probs : numpy.ndarray of shape (K,)
        Reference probabilities of the ``K`` possible responses.
    rewards : numpy.ndarray of shape (K,)
        Reward of each response.
    beta : float
        Strength of the KL penalty. Large values keep the reference; small
        values put all mass on the highest reward.

    Returns
    -------
    numpy.ndarray of shape (K,)
        ``ref_probs * exp(rewards / beta) / Z``, computed in log space.
    """
    logits = np.log(ref_probs) + rewards / beta
    logits -= logits.max()
    probs = np.exp(logits)
    return probs / probs.sum()


def implicit_reward(logp_policy: np.ndarray, logp_ref: np.ndarray, beta: float) -> np.ndarray:
    """Return DPO's implicit reward ``beta * log(pi / pi_ref)``."""
    return beta * (logp_policy - logp_ref)


def dpo_loss(
    policy_chosen: np.ndarray,
    policy_rejected: np.ndarray,
    ref_chosen: np.ndarray,
    ref_rejected: np.ndarray,
    beta: float,
) -> float:
    """Return the DPO loss from sequence log-probabilities.

    Parameters
    ----------
    policy_chosen, policy_rejected : numpy.ndarray of shape (N,) or float
        ``log pi_theta(y | x)`` of the chosen and rejected responses.
    ref_chosen, ref_rejected : numpy.ndarray of shape (N,) or float
        The same under the frozen reference model.
    beta : float
        Strength of the implicit KL penalty.

    Returns
    -------
    float
        ``mean(-log sigmoid(r_hat_w - r_hat_l))``.
    """
    margin = implicit_reward(policy_chosen, ref_chosen, beta) - implicit_reward(
        policy_rejected, ref_rejected, beta
    )
    return float(np.mean(np.logaddexp(0.0, -margin)))


def sequence_log_prob(model: TinyLM, ids: np.ndarray, mask: np.ndarray) -> float:
    """Return the log-probability of the masked tokens of a sequence.

    Parameters
    ----------
    model : TinyLM
        Policy or reference model.
    ids : numpy.ndarray of int, shape (n,)
        Rendered prompt and response.
    mask : numpy.ndarray of int, shape (n,)
        1 on the response tokens whose probabilities are summed.

    Returns
    -------
    float
        ``sum_t mask_t * log p(x_t | x_<t)``.
    """
    return sequence_log_prob_and_grads(model, ids, mask)[0]


def sequence_log_prob_and_grads(
    model: TinyLM, ids: np.ndarray, mask: np.ndarray
) -> tuple[float, Grads]:
    """Return :func:`sequence_log_prob` and its gradient for every trainable weight.

    Notes
    -----
    The masked mean cross-entropy of :func:`~l03.tiny_lm.language_model_loss`
    is ``-log_prob / sum(mask)``, so both the value and the gradient are the
    SFT loss scaled by ``-sum(mask)``.
    """
    loss, grads = language_model_loss(model, ids, mask)
    num_tokens = mask[1:].sum()
    return float(-loss * num_tokens), {k: -num_tokens * g for k, g in grads.items()}


def dpo_loss_and_grads(
    policy: TinyLM, reference: TinyLM, pairs: list[PreferencePair], beta: float
) -> tuple[float, Grads]:
    """Return the DPO loss of a batch of pairs and its gradient for the policy.

    Parameters
    ----------
    policy : TinyLM
        Model being trained.
    reference : TinyLM
        Frozen model the policy started from (the SFT model).
    pairs : list of PreferencePair
        Prompts with a chosen and a rejected response.
    beta : float
        Strength of the implicit KL penalty.

    Returns
    -------
    loss : float
        Mean DPO loss.
    grads : dict of str to numpy.ndarray
        Gradient of the loss for every trainable weight of the policy.
    """
    total: Grads = {k: np.zeros_like(v) for k, v in policy.trainable_parameters().items()}
    losses = []
    for pair in pairs:
        pw, gw = sequence_log_prob_and_grads(policy, pair.chosen, pair.chosen_mask)
        pl, gl = sequence_log_prob_and_grads(policy, pair.rejected, pair.rejected_mask)
        rw = sequence_log_prob(reference, pair.chosen, pair.chosen_mask)
        rl = sequence_log_prob(reference, pair.rejected, pair.rejected_mask)
        losses.append(dpo_loss(pw, pl, rw, rl, beta))
        z = beta * ((pw - rw) - (pl - rl))
        weight = beta * float(sigmoid(-z)) / len(pairs)
        for k in total:
            total[k] += weight * (gl[k] - gw[k])
    return float(np.mean(losses)), total


def dpo_step(
    policy: TinyLM, reference: TinyLM, pairs: list[PreferencePair], beta: float, lr: float
) -> float:
    """Take one gradient step on the DPO loss.

    Parameters
    ----------
    policy, reference : TinyLM
        Model being trained and its frozen starting point.
    pairs : list of PreferencePair
        Preference data.
    beta : float
        Strength of the implicit KL penalty.
    lr : float
        Learning rate.

    Returns
    -------
    float
        The loss before the step.
    """
    loss, grads = dpo_loss_and_grads(policy, reference, pairs, beta)
    sgd_step(policy, grads, lr)
    return loss
