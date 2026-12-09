"""Lecture 04: Reinforcement Learning with LLMs.

From-scratch NumPy implementations of the reinforcement learning methods
that post-train language models: policy gradients, PPO, GRPO and its
length-bias fixes, and on-policy distillation. Builds on Lecture 03
(:mod:`l03.tiny_lm`, :mod:`l03.metrics`), whose trainable model the
policy-update code reuses.

``rewards``
    Subjective and verifiable rewards; a toy arithmetic task with a verifier.
``policy_gradient``
    REINFORCE, baselines and importance sampling on a softmax policy.
``rollout``
    Sampling responses and differentiating their token log-probabilities.
``ppo``
    The clipped surrogate objective, KL estimators, KL-shaped rewards and GAE.
``grpo``
    Group-relative advantages, the GRPO objective, DAPO and Dr. GRPO.
``distillation``
    Forward and reverse KL, mode seeking and on-policy distillation.
"""
