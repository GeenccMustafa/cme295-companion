"""Lecture 03: LLM Training.

From-scratch NumPy implementations of the stages that turn a randomly
initialized network into an assistant: pretraining, supervised finetuning,
parameter-efficient finetuning and preference tuning. Builds on Lecture 01
(:mod:`l01.attention`) and Lecture 02 (:mod:`l02.rope`, :mod:`l02.decoding`).

``metrics``
    Log-likelihood, perplexity and bits per byte.
``data``
    Data mixtures, concatenate-and-chunk and best-fit packing.
``long_context``
    Position interpolation, NTK-aware scaling and YaRN for RoPE.
``tiny_lm``
    A trainable fixed-window language model with hand-written gradients.
``sft``
    Chat templates and loss masking for supervised finetuning.
``lora``
    Low-rank adapters: training, parameter counts and merging.
``reward_model``
    Bradley-Terry preferences and a reward model with a scalar head.
``dpo``
    The KL-regularized RLHF objective, its optimal policy and the DPO loss.
"""
