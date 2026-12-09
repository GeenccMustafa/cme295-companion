r"""Rewards: the number reinforcement learning tries to increase.

Seen as reinforcement learning, a language model is an *agent* whose
*state* is the prompt plus the tokens generated so far, whose *action* is
the next token and whose *policy* :math:`\pi_\theta` is its next-token
distribution. Rewards are hard to define for single tokens, so they are
usually given once per completed response: the policy is then
:math:`\pi_\theta(y \mid x)`, the probability of response :math:`y` given
prompt :math:`x`, and the reward is :math:`r(x, y)`.

There are two kinds of reward:

- **Subjective.** There is no ground truth, only human preference: the
  tone of a story, the helpfulness of an answer. Preferences are turned
  into a reward model with the Bradley-Terry formulation
  (:mod:`l03.reward_model`). Training against it is reinforcement
  learning from human feedback (RLHF) [1]_.
- **Verifiable.** A program checks the response: the final answer of a
  math problem matches the solution, a piece of code passes its tests.
  The reward is deterministic and cannot be argued with. Training against
  it is reinforcement learning with verifiable rewards (RLVR), the method
  behind reasoning models [2]_ [3]_.

This module implements verifiable rewards for a toy arithmetic task that
the demo trains on.

Notes
-----
A verifiable reward only reads the final answer. A response with a wrong
intermediate step but the right answer gets the full reward, so nothing
in the reward says *which* tokens were good: that is the credit
assignment problem that PPO's value function and on-policy distillation
address (:mod:`l04.ppo`, :mod:`l04.distillation`).

The reward does not need to be differentiable: the policy gradient only
differentiates the log-probability of the response, and the reward
multiplies it as a constant (:mod:`l04.policy_gradient`).

References
----------
.. [1] L. Ouyang et al., "Training language models to follow instructions
   with human feedback", 2022. https://arxiv.org/abs/2203.02155
.. [2] N. Lambert et al., "Tülu 3: Pushing Frontiers in Open Language Model
   Post-Training", 2024 (introduces the term RLVR).
   https://arxiv.org/abs/2411.15124
.. [3] DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in
   LLMs via Reinforcement Learning", 2025, Section 2.2.2 (accuracy and
   format rewards). https://arxiv.org/abs/2501.12948

Examples
--------
>>> extract_answer("It is 2026 now. Subtract the birth year: 2026-2020=6. Answer: 6")
6
>>> problem = Problem("what is 2 plus 3 ?", 5)
>>> correctness_reward("5", problem), correctness_reward("6", problem)
(1.0, 0.0)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Problem", "addition_problems", "correctness_reward", "extract_answer"]

_INTEGER = re.compile(r"(?:(?<!\d)-)?(?<!\d)\d+")


@dataclass(frozen=True)
class Problem:
    """A question with a checkable integer answer.

    Attributes
    ----------
    question : str
        The prompt, with words separated by spaces.
    answer : int
        The correct final answer.
    """

    question: str
    answer: int


def addition_problems(max_operand: int) -> list[Problem]:
    """Return every ``a + b`` question with operands from 0 to `max_operand`.

    Parameters
    ----------
    max_operand : int
        Largest operand.

    Returns
    -------
    list of Problem
        ``(max_operand + 1) ** 2`` problems, phrased as ``"what is a plus b ?"``.

    Examples
    --------
    >>> addition_problems(1)[-1]
    Problem(question='what is 1 plus 1 ?', answer=2)
    """
    return [
        Problem(f"what is {a} plus {b} ?", a + b)
        for a in range(max_operand + 1)
        for b in range(max_operand + 1)
    ]


def extract_answer(response: str) -> int | None:
    """Return the last integer in a response, taken as its final answer.

    Parameters
    ----------
    response : str
        Generated text.

    Returns
    -------
    int or None
        The last integer, or None if the response contains none.

    Examples
    --------
    >>> extract_answer("3 plus 4 is 7"), extract_answer("seven")
    (7, None)
    """
    numbers = _INTEGER.findall(response)
    return int(numbers[-1]) if numbers else None


def correctness_reward(response: str, problem: Problem) -> float:
    """Return 1 if the final answer of a response is correct, else 0.

    Parameters
    ----------
    response : str
        Generated text.
    problem : Problem
        The question it answers.

    Returns
    -------
    float
        ``1.0`` when :func:`extract_answer` equals ``problem.answer``.
    """
    return float(extract_answer(response) == problem.answer)
