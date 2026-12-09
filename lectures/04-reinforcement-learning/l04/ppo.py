r"""Proximal Policy Optimization (PPO): advantages, ratio clipping and the KL penalty.

Vanilla REINFORCE has three problems: its gradients are noisy, a
completion-level reward gives every token the same credit, and nothing
limits how far one update moves the policy. PPO [1]_ answers them with
two changes:

**Maximize advantages, not rewards.** A *value model*
:math:`V(x, y_{<t})` is trained jointly with the policy to predict the
final reward expected from a prefix if the rest is sampled from the
policy. Comparing the value after and before a token isolates that
token's contribution: with values 0.70 before "box" and 0.95 after it,
the advantage of "box" is +0.25. The value acts as a token-level
baseline (:func:`gae`).

**Do not move far from before.** The batch is sampled once by
:math:`\pi_{old}` and reused for several updates, so the objective weights
each token by the importance sampling ratio
:math:`\rho_t = \pi_\theta(y_t \mid \cdot) / \pi_{old}(y_t \mid \cdot)`.
Clipping that ratio removes the incentive to push it beyond
:math:`[1 - \varepsilon, 1 + \varepsilon]` (:func:`clipped_surrogate`).
Separately, a KL penalty keeps :math:`\pi_\theta` close to the frozen
reference :math:`\pi_{ref}` (the SFT model), either added to the
objective or folded into the per-token rewards
(:func:`kl_shaped_rewards`) as in RLHF [2]_ [3]_.

Three policies appear, and papers mix up their names: :math:`\pi_\theta`
is being trained, :math:`\pi_{old}` sampled the current batch, and
:math:`\pi_{ref}` is the fixed starting point.

Notes
-----
The clipped surrogate objective (PPO, equation 7) is

.. math::

    J^{CLIP}(\theta) = \mathbb{E}_t\bigl[\min\bigl(\rho_t A_t,\;
        \operatorname{clip}(\rho_t, 1 - \varepsilon, 1 + \varepsilon) A_t\bigr)\bigr].

It is an objective to *maximize*, although the paper writes it
:math:`L`, and its :math:`r_t` is the ratio, not a reward. Its derivative
with respect to :math:`\log \pi_\theta(y_t)` is :math:`\rho_t A_t` except
where the minimum selects a clipped, constant term: :math:`A_t > 0` with
:math:`\rho_t > 1 + \varepsilon`, or :math:`A_t < 0` with
:math:`\rho_t < 1 - \varepsilon`. There the gradient is zero. When the
ratio has moved the *wrong* way the unclipped term is kept, so the
objective still pulls it back. Clipping only removes an incentive; it
does not bound the actual ratio, which shared weights and other samples
can still push outside the interval.

The KL divergence :math:`D_{KL}(\pi_\theta \| \pi_{ref}) = \mathbb{E}_{y \sim \pi_\theta}
[\log \pi_\theta(y) - \log \pi_{ref}(y)]` sums over the whole vocabulary,
so it is estimated from the sampled tokens [4]_. With
:math:`u = \pi_{ref}(y) / \pi_\theta(y)`:

- :math:`k_1 = -\log u`: unbiased, but negative for some samples;
- :math:`k_2 = \tfrac12 (\log u)^2`: biased, always non-negative;
- :math:`k_3 = u - 1 - \log u`: unbiased and always non-negative. GRPO
  uses it (DeepSeekMath, equation 4).

Generalized advantage estimation [5]_ blends the one-step advantage
:math:`\delta_t = r_t + \gamma V_{t+1} - V_t` with longer look-aheads:
:math:`A_t = \sum_l (\gamma\lambda)^l \delta_{t+l}`. :math:`\lambda = 0`
is the "value after minus value before" of the lecture; :math:`\lambda =
1` is the final return minus the value, a Monte Carlo advantage. GAE is
outside the scope of the course exam.

References
----------
.. [1] J. Schulman et al., "Proximal Policy Optimization Algorithms",
   2017, Section 3, equation 7. https://arxiv.org/abs/1707.06347
.. [2] D. M. Ziegler et al., "Fine-Tuning Language Models from Human
   Preferences", 2019, equation 2. https://arxiv.org/abs/1909.08593
.. [3] L. Ouyang et al., "Training language models to follow instructions
   with human feedback", 2022, Section 3.5, equation 2.
   https://arxiv.org/abs/2203.02155
.. [4] J. Schulman, "Approximating KL Divergence", 2020.
   http://joschu.net/blog/kl-approx.html
.. [5] J. Schulman et al., "High-Dimensional Continuous Control Using
   Generalized Advantage Estimation", 2015, equation 16.
   https://arxiv.org/abs/1506.02438

Examples
--------
Midterm IV.9: at :math:`\rho = 1.4` and :math:`\varepsilon = 0.2`,

>>> clipped_surrogate(np.array([1.4, 1.4]), np.array([2.0, -2.0]))
array([ 2.4, -2.8])
>>> clipped_surrogate_grad(np.array([1.4, 1.4]), np.array([2.0, -2.0]))
array([ 0. , -2.8])
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "clipped_surrogate",
    "clipped_surrogate_grad",
    "gae",
    "kl_estimate",
    "kl_estimate_grad",
    "kl_shaped_rewards",
    "ppo_objective",
]

KL_ESTIMATORS = ("k1", "k2", "k3")


def _clip_bounds(eps_low: float, eps_high: float | None) -> tuple[float, float]:
    return 1.0 - eps_low, 1.0 + (eps_low if eps_high is None else eps_high)


def clipped_surrogate(
    ratio: np.ndarray, advantages: np.ndarray, eps_low: float = 0.2, eps_high: float | None = None
) -> np.ndarray:
    """Return ``min(rho A, clip(rho, 1 - eps_low, 1 + eps_high) A)`` elementwise.

    Parameters
    ----------
    ratio : numpy.ndarray
        Importance sampling ratios ``pi_theta / pi_old``.
    advantages : numpy.ndarray
        Advantages, same shape as `ratio` (or broadcastable).
    eps_low : float, default 0.2
        Lower clipping range.
    eps_high : float, optional
        Upper clipping range; defaults to `eps_low`. DAPO's "clip-higher"
        uses a larger value so that unlikely tokens can grow more.

    Returns
    -------
    numpy.ndarray
        The per-token objective to maximize.
    """
    low, high = _clip_bounds(eps_low, eps_high)
    return np.minimum(ratio * advantages, np.clip(ratio, low, high) * advantages)


def clipped_surrogate_grad(
    ratio: np.ndarray, advantages: np.ndarray, eps_low: float = 0.2, eps_high: float | None = None
) -> np.ndarray:
    """Return the derivative of :func:`clipped_surrogate` with respect to ``log pi_theta``.

    Parameters
    ----------
    ratio, advantages : numpy.ndarray
        As in :func:`clipped_surrogate`.
    eps_low : float, default 0.2
        Lower clipping range.
    eps_high : float, optional
        Upper clipping range; defaults to `eps_low`.

    Returns
    -------
    numpy.ndarray
        ``rho * A`` where the objective follows the unclipped term, 0 where
        the minimum selects a clipped constant.
    """
    low, high = _clip_bounds(eps_low, eps_high)
    ratio, advantages = np.broadcast_arrays(ratio, advantages)
    clipped = ((advantages > 0) & (ratio > high)) | ((advantages < 0) & (ratio < low))
    return np.where(clipped, 0.0, ratio * advantages)


def kl_estimate(logp: np.ndarray, logp_ref: np.ndarray, kind: str = "k3") -> np.ndarray:
    """Estimate ``KL(pi || pi_ref)`` from tokens sampled from ``pi``.

    Parameters
    ----------
    logp : numpy.ndarray
        ``log pi(y)`` of the sampled tokens.
    logp_ref : numpy.ndarray
        ``log pi_ref(y)`` of the same tokens.
    kind : {"k1", "k2", "k3"}, default "k3"
        Estimator, see the module notes.

    Returns
    -------
    numpy.ndarray
        One estimate per token; their mean estimates the KL divergence.

    Raises
    ------
    ValueError
        If `kind` is unknown.

    Examples
    --------
    >>> kl_estimate(np.log([0.5, 0.5]), np.log([0.5, 0.25]), "k3").round(4)
    array([0.    , 0.1931])
    """
    log_u = logp_ref - logp
    if kind == "k1":
        return -log_u
    if kind == "k2":
        return 0.5 * log_u**2
    if kind == "k3":
        return np.expm1(log_u) - log_u
    raise ValueError(f"unknown estimator {kind!r}; expected one of {KL_ESTIMATORS}")


def kl_estimate_grad(logp: np.ndarray, logp_ref: np.ndarray, kind: str = "k3") -> np.ndarray:
    """Return the derivative of :func:`kl_estimate` with respect to ``log pi``.

    Parameters
    ----------
    logp, logp_ref : numpy.ndarray
        As in :func:`kl_estimate`.
    kind : {"k1", "k2", "k3"}, default "k3"
        Estimator.

    Returns
    -------
    numpy.ndarray
        ``1`` for k1, ``log pi - log pi_ref`` for k2, ``1 - pi_ref / pi`` for k3.
    """
    log_u = logp_ref - logp
    if kind == "k1":
        return np.ones_like(log_u)
    if kind == "k2":
        return -log_u
    if kind == "k3":
        return -np.expm1(log_u)
    raise ValueError(f"unknown estimator {kind!r}; expected one of {KL_ESTIMATORS}")


def kl_shaped_rewards(
    score: float, logp: np.ndarray, logp_ref: np.ndarray, beta: float
) -> np.ndarray:
    """Turn a completion-level score into per-token rewards with a KL penalty.

    Parameters
    ----------
    score : float
        Reward-model score or verifier output for the whole response.
    logp : numpy.ndarray of shape (T,)
        ``log pi_old(y_t)`` of the response tokens.
    logp_ref : numpy.ndarray of shape (T,)
        ``log pi_ref(y_t)`` of the same tokens.
    beta : float
        Strength of the KL penalty.

    Returns
    -------
    numpy.ndarray of shape (T,)
        ``-beta (log pi - log pi_ref)`` at every token, plus `score` at the
        last one. Their sum is the KL-regularized reward of Lecture 03.

    Examples
    --------
    Both tokens are twice as likely as under the reference:

    >>> kl_shaped_rewards(1.0, np.log([0.5, 0.8]), np.log([0.25, 0.4]), beta=0.1).round(4)
    array([-0.0693,  0.9307])
    """
    rewards = -beta * (np.asarray(logp, dtype=float) - logp_ref)
    rewards[-1] += score
    return rewards


def gae(
    rewards: np.ndarray, values: np.ndarray, gamma: float = 1.0, lam: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """Return generalized advantage estimates and value targets for one response.

    Parameters
    ----------
    rewards : numpy.ndarray of shape (T,)
        Reward received after each response token (often zero except at the
        end, see :func:`kl_shaped_rewards`).
    values : numpy.ndarray of shape (T,)
        Value model predictions ``V(x, y_<t)`` before each token. The value
        after the last token is 0: the response is over.
    gamma : float, default 1.0
        Discount factor; 1 for language models.
    lam : float, default 0.95
        Trade-off between low variance (0) and low bias (1).

    Returns
    -------
    advantages : numpy.ndarray of shape (T,)
        ``A_t = sum_l (gamma lam)^l delta_{t+l}``.
    returns : numpy.ndarray of shape (T,)
        ``A_t + V_t``, the regression targets of the value model.

    Examples
    --------
    The lecture's "In the box ." with values 0.6, 0.7 and 0.95 after the
    first three tokens (0.5 before the first) and a final reward of 1:

    >>> advantages, _ = gae(np.array([0, 0, 0, 1.0]), np.array([0.5, 0.6, 0.7, 0.95]), lam=0)
    >>> advantages.round(2)
    array([0.1 , 0.1 , 0.25, 0.05])
    """
    values = np.asarray(values, dtype=float)
    next_values = np.append(values[1:], 0.0)
    deltas = rewards + gamma * next_values - values
    advantages = np.zeros_like(deltas)
    running = 0.0
    for t in reversed(range(deltas.size)):
        running = deltas[t] + gamma * lam * running
        advantages[t] = running
    return advantages, advantages + values


def ppo_objective(
    logp: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray,
    eps: float = 0.2,
) -> tuple[float, np.ndarray]:
    """Return the clipped objective averaged over tokens, and its gradient.

    Parameters
    ----------
    logp : numpy.ndarray of shape (B, T)
        ``log pi_theta`` of the response tokens of a batch.
    logp_old : numpy.ndarray of shape (B, T)
        ``log pi_old`` of the same tokens, recorded at sampling time.
    advantages : numpy.ndarray of shape (B, T)
        Per-token advantages, for example from :func:`gae`.
    mask : numpy.ndarray of shape (B, T)
        1 on real tokens, 0 on padding.
    eps : float, default 0.2
        Clipping range.

    Returns
    -------
    objective : float
        Mean of :func:`clipped_surrogate` over the real tokens.
    dlogp : numpy.ndarray of shape (B, T)
        Its derivative with respect to `logp`: the per-token weights for
        :func:`l04.rollout.weighted_log_prob_grads`.
    """
    ratio = np.exp(logp - logp_old)
    total = mask.sum()
    objective = (clipped_surrogate(ratio, advantages, eps) * mask).sum() / total
    return float(objective), clipped_surrogate_grad(ratio, advantages, eps) * mask / total
