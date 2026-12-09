r"""On-policy distillation: a teacher grades every token the student samples.

GRPO gives every token of a response the same advantage, so it learns
which steps are good only on average. The wish list for a better signal:

- **on-policy**, like RL: train on the student's own generations, so it
  learns to recover from its own mistakes;
- **dense**, like SFT: a target for every token, not one reward per
  response;
- **no extra training**: no value model, no step-level reward model.

On-policy distillation [1]_ [2]_ meets all three by borrowing an existing,
stronger teacher. The student samples a response; the teacher reads the
prompt and that response with teacher forcing (one parallel pass) and
gives its next-token distribution at every position; the student is
trained to minimize the *reverse* KL divergence to it, token by token:

.. math::

    \mathcal{L}(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\Bigl[
      \frac{1}{|y|} \sum_t D_{KL}\bigl(\pi_\theta(\cdot \mid x, y_{<t})
      \,\big\|\, \pi_T(\cdot \mid x, y_{<t})\bigr)\Bigr].

The penalty lands on the token where the response starts to go wrong.
Later tokens are judged *given* that prefix, so a sensible continuation
of a mistaken step is not penalized again.

Notes
-----
:math:`D_{KL}(P \| Q) = \sum_i p_i \log(p_i / q_i)` asks: in a world
governed by :math:`P`, how bad is it to approximate it with :math:`Q`? It
is not symmetric.

- **Forward KL**, :math:`D_{KL}(T \| S)`, used by classic distillation on
  teacher samples [3]_, is weighted by the teacher. A student that misses
  a teacher mode pays heavily, so a weak student spreads its mass to
  cover every mode ("mean seeking").
- **Reverse KL**, :math:`D_{KL}(S \| T)`, is weighted by the student. It
  forgives the student for ignoring tokens the teacher likes, but heavily
  penalizes mass where the teacher puts almost none: a weak student
  locks onto one teacher mode ("mode seeking"). Its expectation over the
  student's own samples is what makes the method on-policy.
  (:func:`fit_gaussian` shows both on a bimodal target.)

For one position with student logits :math:`z`, student distribution
:math:`s` and teacher log-probabilities :math:`\log t`,

.. math::

    \frac{\partial D_{KL}(s \| t)}{\partial z_j}
      = s_j \bigl(\log s_j - \log t_j - D_{KL}(s \| t)\bigr).

The sampled response is treated as fixed: as in the papers, no gradient
flows through the sampling of the tokens. With a large vocabulary the
full sum is replaced by the single-sample estimate
:math:`\log s(y_t) - \log t(y_t)` (:func:`sampled_reverse_kl`), used as a
negative per-token advantage in an RL-style update [2]_.

**Pros.** Works well in practice; much less compute than RL for the same
quality, and robust with small LoRA ranks [2]_; there is no reward model
to hack: driving the loss to 0 means matching the teacher.
**Limits.** It needs a teacher, the student is bounded by it, and the
teacher can be wrong or find a wrong step plausible given its context.

**Variants.** *Self-distillation* (OPSD) [4]_ uses the student itself as
the teacher, with the reference solution added to the teacher's context
only: pass a `teacher_prompts` with the hint. *Multi-teacher* OPD
(MOPD) [5]_ trains one RL teacher per domain and distills each prompt from
the teacher of its domain, avoiding the forgetting of sequential RL.

References
----------
.. [1] R. Agarwal et al., "On-Policy Distillation of Language Models:
   Learning from Self-Generated Mistakes", ICLR 2024.
   https://arxiv.org/abs/2306.13649
.. [2] K. Lu and Thinking Machines Lab, "On-Policy Distillation", 2025.
   https://thinkingmachines.ai/blog/on-policy-distillation/
.. [3] G. Hinton, O. Vinyals and J. Dean, "Distilling the Knowledge in a
   Neural Network", 2015. https://arxiv.org/abs/1503.02531
.. [4] S. Zhao et al., "Self-Distilled Reasoner: On-Policy
   Self-Distillation for Large Language Models", 2026.
   https://arxiv.org/abs/2601.18734
.. [5] W. Ma et al., "MOPD: Multi-Teacher On-Policy Distillation for
   Capability Integration in LLM Post-Training", 2026.
   https://arxiv.org/abs/2606.30406

Examples
--------
>>> p, q = np.log([0.9, 0.1]), np.log([0.5, 0.5])
>>> round(float(kl_divergence(p, q)), 4), round(float(kl_divergence(q, p)), 4)
(0.3681, 0.5108)
"""

from __future__ import annotations

import numpy as np

from l03.metrics import log_softmax
from l03.tiny_lm import Grads, TinyLM

from .rollout import Rollout, ascent_step, sample_rollouts

__all__ = [
    "discretized_gaussian",
    "fit_gaussian",
    "kl_divergence",
    "on_policy_distillation_loss_and_grads",
    "on_policy_distillation_step",
    "reverse_kl_grad",
    "sampled_reverse_kl",
]


def kl_divergence(log_p: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    """Return ``KL(P || Q) = sum_i p_i (log p_i - log q_i)`` over the last axis.

    Parameters
    ----------
    log_p : numpy.ndarray of shape (..., V)
        Log-probabilities of ``P``, the distribution that weights the sum.
    log_q : numpy.ndarray of shape (..., V)
        Log-probabilities of ``Q``.

    Returns
    -------
    numpy.ndarray of shape (...)
        The divergence, in nats. Terms with ``p_i = 0`` count as 0.
    """
    p = np.exp(log_p)
    return np.sum(p * np.where(p > 0, log_p - log_q, 0.0), axis=-1)


def reverse_kl_grad(student_logits: np.ndarray, teacher_log_probs: np.ndarray) -> np.ndarray:
    """Return the gradient of ``KL(student || teacher)`` with respect to the student logits.

    Parameters
    ----------
    student_logits : numpy.ndarray of shape (..., V)
        Student scores at each position.
    teacher_log_probs : numpy.ndarray of shape (..., V)
        Teacher log-probabilities at the same positions.

    Returns
    -------
    numpy.ndarray of shape (..., V)
        ``s * (log s - log t - KL(s || t))``.
    """
    log_s = log_softmax(student_logits)
    kl = kl_divergence(log_s, teacher_log_probs)[..., None]
    return np.exp(log_s) * (log_s - teacher_log_probs - kl)


def sampled_reverse_kl(logp_student: np.ndarray, logp_teacher: np.ndarray) -> np.ndarray:
    """Return the one-sample estimate ``log s(y_t) - log t(y_t)`` of the per-token reverse KL.

    Parameters
    ----------
    logp_student : numpy.ndarray of shape (T,)
        Student log-probabilities of the tokens it sampled.
    logp_teacher : numpy.ndarray of shape (T,)
        Teacher log-probabilities of the same tokens.

    Returns
    -------
    numpy.ndarray of shape (T,)
        Unbiased for ``KL(s || t)`` at each position because ``y_t ~ s``.
        Its negative is the per-token advantage of an RL-style update.
    """
    return logp_student - logp_teacher


def discretized_gaussian(mu: float, sigma: float, support: np.ndarray) -> np.ndarray:
    """Return the log-probabilities of a Gaussian restricted to a grid and renormalized.

    Parameters
    ----------
    mu, sigma : float
        Mean and standard deviation.
    support : numpy.ndarray of shape (V,)
        Grid points.

    Returns
    -------
    numpy.ndarray of shape (V,)
        Log-probabilities summing to 1 in probability.
    """
    return log_softmax(-0.5 * ((support - mu) / sigma) ** 2)


def fit_gaussian(
    target_log_probs: np.ndarray,
    support: np.ndarray,
    direction: str,
    mus: np.ndarray,
    sigmas: np.ndarray,
) -> tuple[float, float]:
    """Fit a one-mode student to a teacher distribution by grid search.

    Parameters
    ----------
    target_log_probs : numpy.ndarray of shape (V,)
        Teacher log-probabilities over `support`.
    support : numpy.ndarray of shape (V,)
        Grid points.
    direction : {"forward", "reverse"}
        Minimize ``KL(teacher || student)`` or ``KL(student || teacher)``.
    mus, sigmas : numpy.ndarray
        Candidate means and standard deviations.

    Returns
    -------
    tuple of float
        The best ``(mu, sigma)``.

    Raises
    ------
    ValueError
        If `direction` is unknown.

    Examples
    --------
    A teacher with two equal modes at 2 and 8:

    >>> support = np.arange(11.0)
    >>> teacher = np.log(np.exp(-((support - 2) ** 2)) + np.exp(-((support - 8) ** 2)))
    >>> teacher -= np.log(np.exp(teacher).sum())
    >>> grid = np.linspace(0, 10, 101), np.linspace(0.3, 5, 48)
    >>> fit_gaussian(teacher, support, "forward", *grid)[0]  # covers both: mean in between
    5.0
    >>> fit_gaussian(teacher, support, "reverse", *grid)[0]  # picks one mode
    2.0
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"unknown direction {direction!r}; expected 'forward' or 'reverse'")
    best, best_kl = (float(mus[0]), float(sigmas[0])), np.inf
    for mu in mus:
        for sigma in sigmas:
            student = discretized_gaussian(mu, sigma, support)
            if direction == "forward":
                kl = kl_divergence(target_log_probs, student)
            else:
                kl = kl_divergence(student, target_log_probs)
            if kl < best_kl - 1e-12:
                best, best_kl = (float(mu), float(sigma)), kl
    return best


def _response_rows(prompt_len: int, num_tokens: int) -> slice:
    return slice(prompt_len - 1, prompt_len - 1 + num_tokens)


def on_policy_distillation_loss_and_grads(
    student: TinyLM,
    teacher: TinyLM,
    rollouts: list[Rollout],
    teacher_prompts: list[list[int]] | None = None,
) -> tuple[float, Grads]:
    """Return the per-token reverse KL to the teacher on student rollouts, and its gradient.

    Parameters
    ----------
    student : TinyLM
        Model being trained; it sampled `rollouts`.
    teacher : TinyLM
        Frozen teacher. It must share the student's vocabulary; its size
        and context window may differ.
    rollouts : list of Rollout
        Student responses, treated as fixed.
    teacher_prompts : list of list of int, optional
        What the teacher reads instead of each rollout's prompt, for
        example the prompt with a hint (self-distillation). Defaults to
        the rollouts' own prompts.

    Returns
    -------
    loss : float
        Mean of ``KL(student || teacher)`` over all response positions.
    grads : dict of str to numpy.ndarray
        Gradient of the loss for every trainable weight of the student.
    """
    total_tokens = sum(r.response.size for r in rollouts)
    grads: Grads = {k: np.zeros_like(v) for k, v in student.trainable_parameters().items()}
    loss = 0.0
    for i, rollout in enumerate(rollouts):
        num_tokens = rollout.response.size
        t_prompt = (
            rollout.ids[: rollout.prompt_len] if teacher_prompts is None else teacher_prompts[i]
        )
        t_ids = np.concatenate([np.asarray(t_prompt), rollout.response])
        t_log_probs = log_softmax(teacher(t_ids[:-1])[_response_rows(len(t_prompt), num_tokens)])

        logits, cache = student.forward(rollout.ids[:-1])
        rows = _response_rows(rollout.prompt_len, num_tokens)
        loss += float(kl_divergence(log_softmax(logits[rows]), t_log_probs).sum())
        dlogits = np.zeros_like(logits)
        dlogits[rows] = reverse_kl_grad(logits[rows], t_log_probs) / total_tokens
        for k, g in student.backward(cache, dlogits).items():
            grads[k] += g
    return loss / total_tokens, grads


def on_policy_distillation_step(
    student: TinyLM,
    teacher: TinyLM,
    prompts: list[list[int]],
    rng: np.random.Generator,
    lr: float,
    num_samples: int = 4,
    max_new_tokens: int = 4,
    stop_id: int | None = None,
    teacher_prompts: list[list[int]] | None = None,
) -> float:
    """Sample student responses, grade them with the teacher and take one descent step.

    Parameters
    ----------
    student : TinyLM
        Model being trained, updated in place.
    teacher : TinyLM
        Frozen teacher.
    prompts : list of list of int
        Prompts for the student.
    rng : numpy.random.Generator
        Source of randomness for sampling.
    lr : float
        Learning rate.
    num_samples : int, default 4
        Responses sampled per prompt.
    max_new_tokens : int, default 4
        Maximum response length.
    stop_id : int, optional
        Token that ends a response.
    teacher_prompts : list of list of int, optional
        What the teacher reads for each prompt (see
        :func:`on_policy_distillation_loss_and_grads`).

    Returns
    -------
    float
        The loss before the step.
    """
    rollouts, t_prompts = [], []
    for i, prompt in enumerate(prompts):
        rollouts += sample_rollouts(student, prompt, num_samples, rng, max_new_tokens, stop_id)
        t_prompts += [prompt if teacher_prompts is None else teacher_prompts[i]] * num_samples
    loss, grads = on_policy_distillation_loss_and_grads(student, teacher, rollouts, t_prompts)
    ascent_step(student, {k: -g for k, g in grads.items()}, lr)
    return loss
