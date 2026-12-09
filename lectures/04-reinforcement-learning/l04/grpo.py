r"""Group Relative Policy Optimization (GRPO) and its length-bias fixes.

PPO needs a value model, trained jointly with the policy and as large as
it: a lot of memory and engineering. GRPO [1]_ drops it. For each prompt
it samples a *group* of :math:`G` responses at a positive temperature,
scores them, and uses the group itself as the baseline:

.. math::

    \hat A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}
                    {\operatorname{std}(r_1, \dots, r_G)}.

Every token of response :math:`i` gets that advantage. The rest is
PPO's machinery: the clipped importance ratio against the policy that
sampled the group, and a KL penalty against the reference model, here
subtracted from the objective with the :math:`k_3` estimator
(:mod:`l04.ppo`):

.. math::

    J_{GRPO}(\theta) = \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|}
      \sum_{t=1}^{|o_i|} \Bigl\{\min\bigl(\rho_{i,t} \hat A_i,\;
      \operatorname{clip}(\rho_{i,t}, 1 - \varepsilon, 1 + \varepsilon)
      \hat A_i\bigr) - \beta\, \hat D_{KL}\bigl[\pi_\theta \| \pi_{ref}\bigr]_{i,t}\Bigr\}.

GRPO keeps only the policy, the frozen reference and the reward, and the
reward can be a verifier instead of a model (RLVR).

Notes
-----
**Length bias.** The factor :math:`1 / |o_i|` gives each token of a short
response more weight than each token of a long one. For a response with a
negative advantage, every extra token dilutes the penalty, so once the
model cannot improve its wrong answers it can still raise the objective by
making them longer: response lengths keep growing while accuracy
plateaus. Two fixes normalize differently (:func:`token_weights`):

- DAPO [2]_: divide by the total number of tokens of the group,
  :math:`1 / \sum_i |o_i|`, so every token counts the same.
- Dr. GRPO [3]_: divide by a constant (the generation budget) and drop
  the standard deviation, which also over-weights questions that are
  almost always or almost never solved (difficulty bias).

**Clip-higher.** With :math:`\varepsilon = 0.2` a token of probability
0.01 can only grow to 0.012 per update, which discourages exploring
unlikely tokens. DAPO uses a larger upper range,
:math:`\varepsilon_{high} = 0.28`.

**No signal from uniform groups.** When all :math:`G` responses get the
same reward, every advantage is 0. DAPO's dynamic sampling skips such
groups. The standard deviation here is that of the group (dividing by
:math:`G`), as in the midterm; some implementations divide by
:math:`G - 1`.

**Credit assignment.** All tokens of a response share :math:`\hat A_i`:
a correct answer reached through a wrong step reinforces the wrong step
too. Good steps are learned only on average over many groups, which is
noisy and slow. Process supervision would need step-level labels and a
step-level reward model; on-policy distillation (:mod:`l04.distillation`)
is the lecture's alternative.

References
----------
.. [1] Z. Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical
   Reasoning in Open Language Models", 2024, Section 4.1, equations 3 and
   4. https://arxiv.org/abs/2402.03300
.. [2] Q. Yu et al., "DAPO: An Open-Source LLM Reinforcement Learning
   System at Scale", 2025, Section 3. https://arxiv.org/abs/2503.14476
.. [3] Z. Liu et al., "Understanding R1-Zero-Like Training: A Critical
   Perspective", 2025, Section 3.1. https://arxiv.org/abs/2503.20783

Examples
--------
Midterm IV.10: four answers, two correct.

>>> group_advantages(np.array([1.0, 1.0, 0.0, 0.0])).round(4)
array([ 1.,  1., -1., -1.])

The per-token weight of a 2-token and an 8-token response:

>>> token_weights(np.array([2, 8]), "grpo")
array([0.25  , 0.0625])
>>> token_weights(np.array([2, 8]), "dapo")
array([0.1, 0.1])
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from l03.tiny_lm import TinyLM

from .ppo import clipped_surrogate, clipped_surrogate_grad, kl_estimate, kl_estimate_grad
from .rollout import (
    ascent_step,
    pad,
    response_log_probs,
    sample_rollouts,
    weighted_log_prob_grads,
)

__all__ = [
    "LOSS_TYPES",
    "GRPOStats",
    "group_advantages",
    "grpo_objective",
    "grpo_step",
    "token_weights",
]

LOSS_TYPES = ("grpo", "dapo", "dr_grpo")
"""How :func:`token_weights` normalizes the sum over tokens."""


def group_advantages(rewards: np.ndarray, scale: bool = True, eps: float = 1e-6) -> np.ndarray:
    """Return the group-relative advantages of the responses to one prompt.

    Parameters
    ----------
    rewards : numpy.ndarray of shape (G,)
        Reward of each response in the group.
    scale : bool, default True
        Divide by the group's standard deviation. Dr. GRPO sets it to False.
    eps : float, default 1e-6
        Added to the standard deviation so that a group with equal rewards
        gets advantages of 0 instead of a division by zero.

    Returns
    -------
    numpy.ndarray of shape (G,)
        ``(r - mean(r)) / (std(r) + eps)``, or ``r - mean(r)``.
    """
    centered = rewards - rewards.mean()
    return centered / (rewards.std() + eps) if scale else centered


def token_weights(lengths: np.ndarray, loss_type: str, max_len: int | None = None) -> np.ndarray:
    """Return the coefficient that multiplies each token's term in the group objective.

    Parameters
    ----------
    lengths : numpy.ndarray of int, shape (G,)
        Number of tokens ``|o_i|`` of each response.
    loss_type : {"grpo", "dapo", "dr_grpo"}
        ``"grpo"``: ``1 / (G |o_i|)``, a mean per response then over the
        group. ``"dapo"``: ``1 / sum_j |o_j|``, a mean over all tokens.
        ``"dr_grpo"``: ``1 / (G max_len)``, a constant.
    max_len : int, optional
        Generation budget, required for ``"dr_grpo"``.

    Returns
    -------
    numpy.ndarray of shape (G,)
        Weight of every token of response ``i``.

    Raises
    ------
    ValueError
        If `loss_type` is unknown or `max_len` is missing for Dr. GRPO.
    """
    lengths = np.asarray(lengths, dtype=float)
    group = lengths.size
    if loss_type == "grpo":
        return 1.0 / (group * lengths)
    if loss_type == "dapo":
        return np.full(group, 1.0 / lengths.sum())
    if loss_type == "dr_grpo":
        if max_len is None:
            raise ValueError("dr_grpo needs max_len")
        return np.full(group, 1.0 / (group * max_len))
    raise ValueError(f"unknown loss type {loss_type!r}; expected one of {LOSS_TYPES}")


def grpo_objective(
    logp: np.ndarray,
    logp_old: np.ndarray,
    logp_ref: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray,
    beta: float = 0.04,
    eps_low: float = 0.2,
    eps_high: float | None = None,
    loss_type: str = "grpo",
    max_len: int | None = None,
) -> tuple[float, np.ndarray]:
    """Return the GRPO objective of one group and its gradient.

    Parameters
    ----------
    logp : numpy.ndarray of shape (G, T)
        ``log pi_theta`` of each response token (padded).
    logp_old : numpy.ndarray of shape (G, T)
        ``log pi_old``, recorded when the group was sampled.
    logp_ref : numpy.ndarray of shape (G, T)
        ``log pi_ref`` under the frozen reference model.
    advantages : numpy.ndarray of shape (G,)
        One advantage per response, from :func:`group_advantages`.
    mask : numpy.ndarray of shape (G, T)
        1 on real tokens, 0 on padding.
    beta : float, default 0.04
        Strength of the KL penalty (DeepSeekMath's value).
    eps_low : float, default 0.2
        Lower clipping range.
    eps_high : float, optional
        Upper clipping range; defaults to `eps_low`.
    loss_type : {"grpo", "dapo", "dr_grpo"}, default "grpo"
        Normalization of the sum over tokens, see :func:`token_weights`.
    max_len : int, optional
        Generation budget for ``"dr_grpo"``.

    Returns
    -------
    objective : float
        The value to maximize.
    dlogp : numpy.ndarray of shape (G, T)
        Its derivative with respect to `logp`, zero on padding.
    """
    ratio = np.exp(logp - logp_old)
    adv = advantages[:, None]
    weights = token_weights(mask.sum(axis=1), loss_type, max_len)[:, None] * mask
    per_token = clipped_surrogate(ratio, adv, eps_low, eps_high) - beta * kl_estimate(
        logp, logp_ref, "k3"
    )
    grad = clipped_surrogate_grad(ratio, adv, eps_low, eps_high) - beta * kl_estimate_grad(
        logp, logp_ref, "k3"
    )
    return float((weights * per_token).sum()), weights * grad


@dataclass(frozen=True)
class GRPOStats:
    """Summary of one :func:`grpo_step`.

    Attributes
    ----------
    mean_reward : float
        Average reward of the sampled responses.
    objective : float
        GRPO objective before the first update, averaged over prompts.
    mean_length : float
        Average response length in tokens.
    """

    mean_reward: float
    objective: float
    mean_length: float


def grpo_step(
    policy: TinyLM,
    reference: TinyLM,
    tasks: list[tuple[list[int], Callable[[np.ndarray], float]]],
    rng: np.random.Generator,
    lr: float,
    group_size: int = 8,
    max_new_tokens: int = 4,
    stop_id: int | None = None,
    num_updates: int = 1,
    beta: float = 0.04,
    eps_low: float = 0.2,
    eps_high: float | None = None,
    loss_type: str = "grpo",
) -> GRPOStats:
    """Sample a group per prompt, score it and update the policy with GRPO.

    Parameters
    ----------
    policy : TinyLM
        Model being trained, updated in place. It also samples the groups,
        so it is ``pi_old`` for this step.
    reference : TinyLM
        Frozen model for the KL penalty.
    tasks : list of (list of int, callable)
        Prompt tokens and a reward function of the response tokens.
    rng : numpy.random.Generator
        Source of randomness for sampling.
    lr : float
        Learning rate of gradient ascent.
    group_size : int, default 8
        Responses per prompt ``G``.
    max_new_tokens : int, default 4
        Generation budget; also Dr. GRPO's normalizer.
    stop_id : int, optional
        Token that ends a response.
    num_updates : int, default 1
        Gradient steps on the same rollouts (``mu`` in DeepSeekMath). With
        1, the ratio is 1 and clipping never triggers.
    beta : float, default 0.04
        Strength of the KL penalty.
    eps_low : float, default 0.2
        Lower clipping range.
    eps_high : float, optional
        Upper clipping range; defaults to `eps_low`.
    loss_type : {"grpo", "dapo", "dr_grpo"}, default "grpo"
        Token normalization; ``"dr_grpo"`` also turns off the std scaling.

    Returns
    -------
    GRPOStats
        Average reward, objective and length of the sampled responses.
    """
    groups = []
    for prompt, reward_fn in tasks:
        rollouts = sample_rollouts(policy, prompt, group_size, rng, max_new_tokens, stop_id)
        rewards = np.array([reward_fn(r.response) for r in rollouts])
        advantages = group_advantages(rewards, scale=loss_type != "dr_grpo")
        logp_old = [response_log_probs(policy, r) for r in rollouts]
        logp_ref = [response_log_probs(reference, r) for r in rollouts]
        groups.append((rollouts, rewards, advantages, pad(logp_old)[0], pad(logp_ref)[0]))

    objectives = []
    for update in range(num_updates):
        total = {k: np.zeros_like(v) for k, v in policy.trainable_parameters().items()}
        for rollouts, _, advantages, logp_old, logp_ref in groups:
            logp, mask = pad([response_log_probs(policy, r) for r in rollouts])
            objective, dlogp = grpo_objective(
                logp,
                logp_old,
                logp_ref,
                advantages,
                mask,
                beta=beta,
                eps_low=eps_low,
                eps_high=eps_high,
                loss_type=loss_type,
                max_len=max_new_tokens,
            )
            if update == 0:
                objectives.append(objective)
            for i, rollout in enumerate(rollouts):
                weights = dlogp[i, : rollout.response.size] / len(tasks)
                _, grads = weighted_log_prob_grads(policy, rollout, weights)
                for k in total:
                    total[k] += grads[k]
        ascent_step(policy, total, lr)

    rewards = np.concatenate([g[1] for g in groups])
    lengths = [r.response.size for g in groups for r in g[0]]
    return GRPOStats(float(rewards.mean()), float(np.mean(objectives)), float(np.mean(lengths)))
