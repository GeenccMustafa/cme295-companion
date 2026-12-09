# Lecture 04: Reinforcement Learning with LLMs

**Date:** 2026-10-16 · **Length:** 1:43:27 · **Video:** <https://www.youtube.com/watch?v=3Vaj0Oka_t4> · **Slides:** [PDF](https://cme295.stanford.edu/slides/fall26-cme295-lecture4.pdf)

How the last two training stages actually work: preference tuning and reasoning both raise the probability of responses that earn high rewards. The lecture derives the policy gradient, lists its three problems (noisy gradients, no token-level credit, unbounded updates), and follows how PPO, GRPO and on-policy distillation each fix some of them.

```
REINFORCE        maximize rewards
   │  + baseline: value model (token-level advantages)   + clipping, KL penalty
   ▼
PPO              maximize advantages, don't deviate too much from before
   │  − value model: compare each response with its group
   ▼
GRPO             maximize group-relative advantages (DAPO, Dr. GRPO fix its length bias)
   │  − one reward per response: let a teacher grade every token instead
   ▼
On-policy distillation   minimize reverse KL to a teacher on the student's own samples
```

## Learning objectives

After this lecture you should be able to:

1. Map token-by-token generation onto states, actions, a policy and rewards, and tell subjective rewards (RLHF) from verifiable ones (RLVR).
2. Derive the policy gradient with the log-derivative trick and write the REINFORCE update.
3. Explain why a baseline lowers the variance without changing the expected gradient, and why importance sampling lets a batch be reused.
4. State PPO's clipped objective, say which term the minimum selects for each sign of the advantage, and explain what clipping does and does not guarantee.
5. Explain the value function, the advantage it gives each token, and the KL penalty to the reference model; tell π_θ, π_old and π_ref apart.
6. Compute GRPO's group-relative advantages and explain its length and difficulty biases and how DAPO and Dr. GRPO remove them.
7. Explain why outcome rewards give no token-level credit, and how on-policy distillation with the reverse KL supplies it.
8. Compare forward and reverse KL (mean seeking and mode seeking), and describe self-distillation and multi-teacher distillation.

## Topics

| # | Time | Topic | Code |
|---|---|---|---|
| 1 | [0:00](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=0s) | Introduction | |
| 2 | [6:35](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=395s) | RL setup | [1_rewards.py](l04/1_rewards.py), [3_rollout.py](l04/3_rollout.py) |
| 3 | [9:32](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=572s) | Reward design | [1_rewards.py](l04/1_rewards.py) |
| 4 | [12:23](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=743s) | Policy gradient | [2_policy_gradient.py](l04/2_policy_gradient.py) |
| 5 | [17:12](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1032s) | Derivation of the gradient | [2_policy_gradient.py](l04/2_policy_gradient.py) |
| 6 | [23:50](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1430s) | REINFORCE | [2_policy_gradient.py](l04/2_policy_gradient.py) (`reinforce`) |
| 7 | [25:51](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1551s) | Importance sampling ratio | [2_policy_gradient.py](l04/2_policy_gradient.py), [3_rollout.py](l04/3_rollout.py) |
| 8 | [33:22](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2002s) | Challenges of policy gradients | [2_policy_gradient.py](l04/2_policy_gradient.py) (`estimator_variance`) |
| 9 | [40:34](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2434s) | Proximal Policy Optimization (PPO) | [4_ppo.py](l04/4_ppo.py) |
| 10 | [42:49](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2569s) | Value function and advantage | [4_ppo.py](l04/4_ppo.py) (`gae`) |
| 11 | [51:16](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3076s) | Policy ratio | [4_ppo.py](l04/4_ppo.py) |
| 12 | [53:03](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3183s) | Ratio clipping | [4_ppo.py](l04/4_ppo.py) (`clipped_surrogate`) |
| 13 | [57:45](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3465s) | KL Penalty | [4_ppo.py](l04/4_ppo.py) (`kl_estimate`, `kl_shaped_rewards`) |
| 14 | [59:48](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3588s) | Connection with DPO | [l03/8_dpo.py](../03-llm-training/l03/8_dpo.py), [Exercises](EXERCISES.md) |
| 15 | [1:07:29](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4049s) | Group Relative Policy Optimization (GRPO) | [5_grpo.py](l04/5_grpo.py) |
| 16 | [1:09:42](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4182s) | Comparison of GRPO and PPO | [5_grpo.py](l04/5_grpo.py), [4_ppo.py](l04/4_ppo.py) |
| 17 | [1:18:25](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4705s) | Limitations of GRPO | [5_grpo.py](l04/5_grpo.py) (`token_weights`) |
| 18 | [1:22:41](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4961s) | DAPO, Dr. GRPO | [5_grpo.py](l04/5_grpo.py) (`loss_type`, `eps_high`) |
| 19 | [1:25:17](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5117s) | On-Policy Distillation (OPD) | [6_distillation.py](l04/6_distillation.py) |
| 20 | [1:39:32](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5972s) | Self (OPSD) and Multi-Teacher (OPD) variants | [6_distillation.py](l04/6_distillation.py) (`teacher_prompts`), [Exercises](EXERCISES.md) |

## One update rule for every method

Every method in this lecture samples responses, gives each response token a weight wₜ and follows the gradient of Σₜ wₜ log π_θ(yₜ | x, y₍<ₜ₎). [3_rollout.py](l04/3_rollout.py) implements that once for the Lecture 03 `TinyLM`; the methods only change the weights:

| Method | Weight of token t of response i |
|---|---|
| REINFORCE | R(x, yᵢ) |
| REINFORCE with a baseline | R(x, yᵢ) − b |
| PPO | ρᵢ,ₜ Aᵢ,ₜ (0 where clipped), Aᵢ,ₜ from the value model |
| GRPO | ρᵢ,ₜ Âᵢ (0 where clipped) − β (1 − π_ref/π_θ), times 1/(G\|oᵢ\|) |
| On-policy distillation | none: the exact reverse KL is differentiated through the logits |

## Key formulas

**Policy gradient (log-derivative trick):**
∇_θ E_{τ∼π_θ}[R(τ)] = E_{τ∼π_θ}[R(τ) ∇_θ log π_θ(τ)], update θ ← θ + α ∇J

**Baseline and advantage:**
E[b ∇ log π_θ] = 0, so A = R − b leaves the gradient unbiased and lowers its variance

**Importance sampling:**
E_{τ∼π_θ}[R] = E_{τ∼π_old}[ρ R], ρ = π_θ(τ) / π_old(τ)

**PPO clipped objective (to maximize):**
J = E_t[min(ρₜ Aₜ, clip(ρₜ, 1 − ε, 1 + ε) Aₜ)]

**Value-based advantage (λ = 0), GAE:**
δₜ = rₜ + γ V(sₜ₊₁) − V(sₜ), Aₜ = Σₗ (γλ)ˡ δₜ₊ₗ

**KL estimators, u = π_ref(y) / π_θ(y), y ∼ π_θ:**
k₁ = −log u · k₂ = ½ (log u)² · k₃ = u − 1 − log u (unbiased and ≥ 0; GRPO)

**GRPO:**
Âᵢ = (rᵢ − mean(r)) / std(r)
J = (1/G) Σᵢ (1/|oᵢ|) Σₜ [min(ρᵢ,ₜ Âᵢ, clip(ρᵢ,ₜ, 1 − ε, 1 + ε) Âᵢ) − β k₃]

**Length normalization:**
GRPO 1/(G|oᵢ|) · DAPO 1/Σⱼ|oⱼ| · Dr. GRPO 1/(G · L_max), and no division by std(r)

**Reverse KL for on-policy distillation:**
L = E_{y∼π_θ} (1/|y|) Σₜ Σ_v π_θ(v | ·) log(π_θ(v | ·) / π_T(v | ·))
∂KL(s‖t)/∂zⱼ = sⱼ (log sⱼ − log tⱼ − KL(s‖t))

## Real configurations

The arguments of this lecture's functions correspond to keys of TRL's `GRPOConfig` and to settings reported in the papers:

| Concept | Here | TRL `GRPOConfig` | Paper values |
|---|---|---|---|
| Group size G | `group_size` | `num_generations` | 64 (DeepSeekMath), 16 (DAPO) |
| KL strength β | `beta` | `beta` | 0.04 (DeepSeekMath); DAPO drops the KL term |
| Clipping ε | `eps_low` | `epsilon` | 0.2 (DAPO) |
| Clip-higher | `eps_high` | `epsilon_high` | 0.28 (DAPO) |
| Updates per batch μ | `num_updates` | `num_iterations` | 1 (DeepSeekMath) |
| Token normalization | `loss_type` | `loss_type` | `"grpo"`, `"dapo"`, `"dr_grpo"` |
| Std scaling | `scale` | `scale_rewards` | off in Dr. GRPO |
| Generation budget | `max_new_tokens` | `max_completion_length` | |

Sources: [TRL GRPO trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer), [DeepSeekMath](https://arxiv.org/abs/2402.03300) Section 4.2, [DAPO](https://arxiv.org/abs/2503.14476) Section 4.1.

## Code in this folder

This lecture trains the `TinyLM` of [l03/4_tiny_lm.py](../03-llm-training/l03/4_tiny_lm.py) and reuses `log_softmax` from [l03/1_metrics.py](../03-llm-training/l03/1_metrics.py); the demo also uses the chat template of [l03/5_sft.py](../03-llm-training/l03/5_sft.py). Lecture 03's [8_dpo.py](../03-llm-training/l03/8_dpo.py) holds the KL-regularized RLHF objective that PPO optimizes and DPO bypasses.

| File | What it implements |
|---|---|
| [l04/1_rewards.py](l04/1_rewards.py) | Subjective and verifiable rewards, final-answer extraction, a toy addition task |
| [l04/2_policy_gradient.py](l04/2_policy_gradient.py) | Softmax policy, score function, exact and REINFORCE gradients, estimator variance, importance sampling, REINFORCE training |
| [l04/3_rollout.py](l04/3_rollout.py) | Sampling rollouts, scoring them in one pass, gradient of weighted token log-probabilities, gradient ascent |
| [l04/4_ppo.py](l04/4_ppo.py) | Clipped surrogate and its gradient, k1/k2/k3 KL estimators, KL-shaped rewards, GAE, the PPO objective |
| [l04/5_grpo.py](l04/5_grpo.py) | Group advantages, GRPO/DAPO/Dr. GRPO token weights, the GRPO objective, a full GRPO step on `TinyLM` |
| [l04/6_distillation.py](l04/6_distillation.py) | Forward and reverse KL, mode seeking, reverse-KL gradient, on-policy distillation (with an optional teacher prompt for self-distillation) |
| [demo.py](demo.py) | Baseline variance, PPO clipping table, KL estimators, GRPO biases, then SFT → GRPO → on-policy distillation on an addition task |
| [tests/](tests/) | Unit, property-based and gradient-checking tests, including midterm questions IV.6, IV.7, IV.9 and IV.10 |

```bash
uv run python lectures/04-reinforcement-learning/demo.py
uv run pytest lectures/04-reinforcement-learning
```

PPO's value model is described and its advantages are computed from given values (`gae`), but no value head is trained here; that is [coding exercise 2](EXERCISES.md).

## Exercises

See [EXERCISES.md](EXERCISES.md) and the worked answers in [SOLUTIONS.md](SOLUTIONS.md).

## Further reading

- Williams, 1992. [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696) (REINFORCE)
- Sutton and Barto, 2018. [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), Chapter 13 (policy gradient methods)
- Schulman et al., 2015. [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- Schulman et al., 2017. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- Ziegler et al., 2019. [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593) (per-token KL penalty in the reward)
- Ouyang et al., 2022. [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT)
- Schulman, 2020. [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)
- Ahmadian et al., 2024. [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740) (RLOO)
- Rafailov et al., 2023. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- Shao et al., 2024. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO)
- Lambert et al., 2024. [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124) (RLVR)
- DeepSeek-AI, 2025. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- Yu et al., 2025. [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)
- Liu et al., 2025. [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (Dr. GRPO)
- Lightman et al., 2023. [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (process supervision)
- Agarwal et al., 2023. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
- Lu and Thinking Machines Lab, 2025. [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Zhao et al., 2026. [Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734) (OPSD)
- Ma et al., 2026. [MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)
