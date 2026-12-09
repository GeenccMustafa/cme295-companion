r"""Policy gradients on a toy policy: REINFORCE, baselines and importance sampling.

Reinforcement learning changes the weights so that generations with high
rewards become more likely. The objective is the expected reward,

.. math::

    J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]
              = \int R(\tau)\, \pi_\theta(\tau)\, d\tau,

where a trajectory :math:`\tau` is, for an LLM, a prompt :math:`x` from
the dataset and a response :math:`y \sim \pi_\theta(\cdot \mid x)`. The
reward model or verifier is frozen, so only :math:`\pi_\theta` depends on
:math:`\theta`. With :math:`\nabla \pi = \pi \nabla \log \pi`,

.. math::

    \nabla_\theta J(\theta)
      = \mathbb{E}_{\tau \sim \pi_\theta}\bigl[R(\tau)\,
        \nabla_\theta \log \pi_\theta(\tau)\bigr].

This *policy gradient* raises the log-probability of every sampled
trajectory in proportion to its reward. REINFORCE [1]_ estimates it by
Monte Carlo: sample a response, score it, compute
:math:`R\, \nabla_\theta \log \pi_\theta(y \mid x)`, and take a step of
gradient *ascent*, :math:`\theta \leftarrow \theta + \alpha \nabla J`.

Here the policy is a softmax over :math:`K` candidate responses with
logits :math:`\theta` (a "bandit"), so every expectation can also be
computed exactly. :mod:`l04.rollout` applies the same estimator to a
language model, one token at a time.

Notes
-----
**Score function.** For a softmax policy,
:math:`\nabla_\theta \log \pi_\theta(a) = e_a - \pi_\theta`, with
:math:`e_a` the one-hot vector of action :math:`a`. The exact gradient is
therefore :math:`\nabla J = \pi \odot (R - \bar R)`, with
:math:`\bar R = \sum_a \pi(a) R(a)`.

**Baselines.** Subtracting a constant :math:`b` from the reward leaves the
expected gradient unchanged, because
:math:`\mathbb{E}[\nabla \log \pi] = \nabla \sum_a \pi(a) = 0`, but it can
shrink the variance enormously. With two equally likely answers rewarded
101 and 100, the single-sample estimate of the gradient of the good
answer's logit is 50.5 or −50: its mean, 0.25, is buried in noise. With
the baseline 100.5 it is 0.25 every time. :math:`R - b` is an
*advantage*: how much better than expected a response was.

**Importance sampling.** Sampling a response is slow (one token at a
time) while scoring a known response is fast (all positions in
parallel). To reuse samples from a fixed policy :math:`\pi_{old}` for
several updates, rewrite the objective as

.. math::

    J(\theta) = \mathbb{E}_{\tau \sim \pi_{old}}\Bigl[
        \frac{\pi_\theta(\tau)}{\pi_{old}(\tau)} R(\tau)\Bigr],

where :math:`\rho = \pi_\theta / \pi_{old}` is the importance sampling
ratio. The lecture writes it :math:`\rho` because papers often call it
:math:`r`, the usual letter for a reward.

References
----------
.. [1] R. J. Williams, "Simple statistical gradient-following algorithms
   for connectionist reinforcement learning", Machine Learning 8, 1992.
   https://doi.org/10.1007/BF00992696
.. [2] R. S. Sutton and A. G. Barto, "Reinforcement Learning: An
   Introduction", 2nd edition, 2018, Sections 13.2 to 13.4.
   http://incompleteideas.net/book/the-book-2nd.html

Examples
--------
The lecture's two answers with rewards 101 and 100, equally likely:

>>> logits, rewards = np.zeros(2), np.array([101.0, 100.0])
>>> exact_policy_gradient(logits, rewards)
array([ 0.25, -0.25])
>>> estimator_variance(logits, rewards, baseline=0.0).round(2)
array([2525.06, 2525.06])
>>> estimator_variance(logits, rewards, baseline=100.5)
array([0., 0.])
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "estimator_variance",
    "exact_policy_gradient",
    "expected_reward",
    "importance_sampled_objective",
    "reinforce",
    "reinforce_estimate",
    "score_function",
    "softmax_policy",
]


def softmax_policy(logits: np.ndarray) -> np.ndarray:
    """Return the action probabilities of a softmax policy.

    Parameters
    ----------
    logits : numpy.ndarray of shape (K,)
        Policy parameters ``theta``.

    Returns
    -------
    numpy.ndarray of shape (K,)
        ``pi_theta``, computed stably.
    """
    z = np.exp(logits - logits.max())
    return z / z.sum()


def expected_reward(logits: np.ndarray, rewards: np.ndarray) -> float:
    """Return the objective ``J(theta) = sum_a pi(a) R(a)``.

    Parameters
    ----------
    logits : numpy.ndarray of shape (K,)
        Policy parameters.
    rewards : numpy.ndarray of shape (K,)
        Reward of each action.

    Returns
    -------
    float
        Expected reward under the policy.
    """
    return float(softmax_policy(logits) @ rewards)


def score_function(logits: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Return ``grad_theta log pi(a)`` for each action.

    Parameters
    ----------
    logits : numpy.ndarray of shape (K,)
        Policy parameters.
    actions : numpy.ndarray of int, shape (N,)
        Sampled actions.

    Returns
    -------
    numpy.ndarray of shape (N, K)
        ``one_hot(a) - pi`` for every action.
    """
    return np.eye(len(logits))[actions] - softmax_policy(logits)


def exact_policy_gradient(logits: np.ndarray, rewards: np.ndarray) -> np.ndarray:
    """Return ``grad J = E[R grad log pi] = pi * (R - J)`` by enumeration.

    Parameters
    ----------
    logits : numpy.ndarray of shape (K,)
        Policy parameters.
    rewards : numpy.ndarray of shape (K,)
        Reward of each action.

    Returns
    -------
    numpy.ndarray of shape (K,)
        The exact policy gradient.
    """
    pi = softmax_policy(logits)
    return pi * (rewards - pi @ rewards)


def reinforce_estimate(
    logits: np.ndarray, actions: np.ndarray, rewards: np.ndarray, baseline: float = 0.0
) -> np.ndarray:
    """Return the REINFORCE estimate of the policy gradient from samples.

    Parameters
    ----------
    logits : numpy.ndarray of shape (K,)
        Policy parameters.
    actions : numpy.ndarray of int, shape (N,)
        Actions sampled from the policy.
    rewards : numpy.ndarray of shape (N,)
        Reward of each sampled action.
    baseline : float, default 0.0
        Constant subtracted from every reward.

    Returns
    -------
    numpy.ndarray of shape (K,)
        ``mean_i (R_i - b) (one_hot(a_i) - pi)``: unbiased for any `baseline`.
    """
    advantages = np.asarray(rewards, dtype=float) - baseline
    return (advantages[:, None] * score_function(logits, actions)).mean(axis=0)


def estimator_variance(logits: np.ndarray, rewards: np.ndarray, baseline: float) -> np.ndarray:
    """Return the exact variance of the single-sample REINFORCE estimate.

    Parameters
    ----------
    logits : numpy.ndarray of shape (K,)
        Policy parameters.
    rewards : numpy.ndarray of shape (K,)
        Reward of each action.
    baseline : float
        Constant subtracted from every reward.

    Returns
    -------
    numpy.ndarray of shape (K,)
        Variance of each coordinate of ``(R(a) - b)(one_hot(a) - pi)`` for
        ``a ~ pi``.
    """
    pi = softmax_policy(logits)
    samples = (rewards - baseline)[:, None] * score_function(logits, np.arange(len(logits)))
    mean = pi @ samples
    return pi @ (samples - mean) ** 2


def importance_sampled_objective(
    rewards: np.ndarray, logp_new: np.ndarray, logp_old: np.ndarray
) -> float:
    """Estimate ``J(theta)`` from samples of another policy.

    Parameters
    ----------
    rewards : numpy.ndarray of shape (N,)
        Rewards of trajectories sampled from ``pi_old``.
    logp_new : numpy.ndarray of shape (N,)
        Their log-probabilities under the current policy ``pi_theta``.
    logp_old : numpy.ndarray of shape (N,)
        Their log-probabilities under ``pi_old``.

    Returns
    -------
    float
        ``mean(rho * R)`` with ``rho = pi_theta / pi_old``.

    Examples
    --------
    A uniform old policy drew each of two answers once; the correct one is
    now 90% likely, so the new policy's expected reward is 0.9:

    >>> old, new = np.log([0.5, 0.5]), np.log([0.9, 0.1])
    >>> round(importance_sampled_objective(np.array([1.0, 0.0]), new, old), 6)
    0.9
    """
    return float(np.mean(np.exp(logp_new - logp_old) * rewards))


def reinforce(
    logits: np.ndarray,
    rewards: np.ndarray,
    steps: int,
    lr: float,
    batch_size: int,
    rng: np.random.Generator,
    use_baseline: bool = True,
) -> tuple[np.ndarray, list[float]]:
    """Train a softmax policy with REINFORCE.

    Parameters
    ----------
    logits : numpy.ndarray of shape (K,)
        Initial policy parameters (not modified).
    rewards : numpy.ndarray of shape (K,)
        Reward of each action, revealed only for sampled actions.
    steps : int
        Number of updates.
    lr : float
        Learning rate of gradient ascent.
    batch_size : int
        Actions sampled per update.
    rng : numpy.random.Generator
        Source of randomness.
    use_baseline : bool, default True
        Subtract the batch's mean reward, as GRPO does with its group. The
        mean includes the sample itself, which scales the expected gradient
        by ``1 - 1/batch_size``; a leave-one-out mean (RLOO) avoids it.

    Returns
    -------
    logits : numpy.ndarray of shape (K,)
        Trained parameters.
    history : list of float
        Expected reward before every update.
    """
    theta = np.array(logits, dtype=float)
    history = []
    for _ in range(steps):
        history.append(expected_reward(theta, rewards))
        actions = rng.choice(len(theta), size=batch_size, p=softmax_policy(theta))
        sampled = rewards[actions]
        baseline = sampled.mean() if use_baseline else 0.0
        theta += lr * reinforce_estimate(theta, actions, sampled, baseline)
    return theta, history
