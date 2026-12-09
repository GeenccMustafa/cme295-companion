# Lecture 03: LLM Training

**Date:** 2026-10-09 · **Length:** 1:44:32 · **Video:** <https://www.youtube.com/watch?v=S3bCDcJhz4s> · **Slides:** [PDF](https://cme295.stanford.edu/slides/fall26-cme295-lecture3.pdf)

How a randomly initialized decoder becomes an assistant: pretraining on trillions of tokens, midtraining and context extension, supervised finetuning on conversations, cheap finetuning with LoRA, and preference tuning with a reward model (RLHF) or directly from preference pairs (DPO). The lecture ends with reasoning models, GRPO and on-policy distillation, which Lecture 04 treats in depth.

```
random weights
   │  pretraining: next-token cross-entropy on web, code, math (trillions of tokens)
   ▼
base model ─── midtraining: higher-quality data, longer context (RoPE scaling)
   │  SFT: chat template, loss on the assistant's tokens only (LoRA: train a low-rank update)
   ▼
instruct model
   │  preference tuning: reward model + RL (RLHF), or DPO on preference pairs
   ▼
aligned model ─── reasoning RL (GRPO), on-policy distillation (Lecture 04)
```

## Learning objectives

After this lecture you should be able to:

1. Derive the cross-entropy pretraining objective from maximum likelihood, and convert a loss to perplexity and bits per byte.
2. Explain data mixtures, repetition, midtraining and why packing strategies differ between pretraining and long-context training.
3. Explain why a RoPE model fails beyond its training length, and how position interpolation, NTK-aware scaling and YaRN fix it.
4. Explain what SFT changes, render a conversation with a chat template and apply a loss mask.
5. Implement LoRA, count its trainable parameters and merge it back into the base weights.
6. Derive the Bradley-Terry model and train a reward model on preference pairs.
7. State the KL-regularized RLHF objective, its optimal policy and how DPO turns it into a supervised loss.
8. Explain at a high level what reasoning models, GRPO, on-policy distillation and distillation to small models do.

## Topics

| # | Time | Topic | Code |
|---|---|---|---|
| 1 | [0:00](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=0s) | Introduction | |
| 2 | [3:36](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=216s) | Pretraining | [4_tiny_lm.py](l03/4_tiny_lm.py) |
| 3 | [10:33](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=633s) | Cross-entropy loss | [1_metrics.py](l03/1_metrics.py), [4_tiny_lm.py](l03/4_tiny_lm.py) |
| 4 | [17:15](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1035s) | Data mixtures | [2_data.py](l03/2_data.py) |
| 5 | [22:18](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1338s) | Midtraining | [2_data.py](l03/2_data.py) (best-fit packing) |
| 6 | [23:41](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1421s) | Long context training | [3_long_context.py](l03/3_long_context.py) |
| 7 | [31:47](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1907s) | Supervised finetuning (SFT) | [5_sft.py](l03/5_sft.py) |
| 8 | [40:15](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=2415s) | Low-Rank Adaptation (LoRA) | [6_lora.py](l03/6_lora.py) |
| 9 | [46:37](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=2797s) | Preference tuning | [7_reward_model.py](l03/7_reward_model.py) |
| 10 | [54:44](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3284s) | Bradley-Terry formulation | [7_reward_model.py](l03/7_reward_model.py) |
| 11 | [1:01:49](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3709s) | Reinforcement Learning from Human Feedback (RLHF) | [8_dpo.py](l03/8_dpo.py) (objective and optimal policy) |
| 12 | [1:05:38](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3938s) | Direct Preference Optimization (DPO) | [8_dpo.py](l03/8_dpo.py) |
| 13 | [1:12:08](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=4328s) | Reasoning | [Exercises](EXERCISES.md) |
| 14 | [1:20:56](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=4856s) | Group Relative Policy Optimization (GRPO) | [Exercises](EXERCISES.md); code in [Lecture 04](../04-reinforcement-learning/) |
| 15 | [1:23:31](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=5011s) | On-Policy Distillation (OPD) | [Exercises](EXERCISES.md) |
| 16 | [1:27:47](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=5267s) | End-to-end example | [demo.py](demo.py) |

## Why a tiny model with hand-written gradients

Training needs gradients, and this repository uses NumPy only. Instead of an automatic-differentiation library, the training stages run on the neural probabilistic language model of Bengio et al. (2003) in [4_tiny_lm.py](l03/4_tiny_lm.py): a fixed window of previous tokens, one hidden layer and a softmax. Its backward pass fits on one screen, and every gradient is checked against finite differences. It exposes the same interface as the Lecture 02 Transformer (logits per position, row `t` scoring token `t + 1`), so the SFT, LoRA, reward-model and DPO code does not depend on the architecture.

## Key formulas

**Pretraining loss (cross-entropy, nats):**
L_CE = −(1/T) Σₜ log p_θ(xₜ | x₍<ₜ₎), perplexity = exp(L_CE)

**Bits per byte (comparable across tokenizers):**
BPB = (L_T / L_B) · L_CE / ln 2, with L_T tokens and L_B UTF-8 bytes

**Epochs of a source in a mixture:**
epochsᵢ = wᵢ · T / Uᵢ

**Context extension by s = L′ / L:**
PI: m → m / s · NTK-aware: b′ = b · s^(d/(d−2)) · YaRN: θ′ᵢ = (1 − γ(rᵢ)) θᵢ / s + γ(rᵢ) θᵢ with rᵢ = L θᵢ / 2π, and q, k scaled by 0.1 ln s + 1

**SFT with a loss mask mₜ:**
L_SFT = −Σₜ mₜ log p_θ(xₜ | x₍<ₜ₎) / Σₜ mₜ

**LoRA:**
h = W₀x + (α / r) B A x, B ∈ ℝ^(d_out×r), A ∈ ℝ^(r×d_in), B initialized to 0

**Bradley-Terry and the reward model loss:**
p(y_w ≻ y_l) = σ(r_w − r_l), L_RM = −E[log σ(r(x, y_w) − r(x, y_l))]

**RLHF objective:**
max E_{y∼π_θ}[r(x, y)] − β KL(π_θ ‖ π_ref)

**Its optimal policy and DPO:**
π*(y | x) ∝ π_ref(y | x) exp(r(x, y) / β)
L_DPO = −E[log σ(β log π_θ(y_w|x)/π_ref(y_w|x) − β log π_θ(y_l|x)/π_ref(y_l|x))]

## Real configurations

The arguments of this lecture's functions correspond to keys in released configuration files:

| Concept | Here | Config key | Example |
|---|---|---|---|
| RoPE base | `base` | `rope_theta` | 10000 (DeepSeek-V3) |
| Context extension factor | `scale` | `rope_scaling.factor` | 40 (DeepSeek-V3) |
| Pretraining window | `original_context` | `rope_scaling.original_max_position_embeddings` | 4096 (DeepSeek-V3) |
| YaRN ramp thresholds | `beta`, `alpha` | `rope_scaling.beta_fast`, `beta_slow` | 32, 1 (DeepSeek-V3) |
| LoRA rank | `rank` | `r` (PEFT `LoraConfig`) | |
| LoRA scale numerator | `alpha` | `lora_alpha` | |
| Adapted layers | `layers` | `target_modules` | `"all-linear"` |

Sources: [DeepSeek-V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [PEFT LoRA reference](https://huggingface.co/docs/peft/package_reference/lora).

## Code in this folder

This lecture reuses `rope_frequencies` from [l02/3_rope.py](../02-large-language-models/l02/3_rope.py) and `sample_next_token` from [l02/6_decoding.py](../02-large-language-models/l02/6_decoding.py). The tests compare against `cross_entropy` from [l01/6_transformer.py](../01-transformers/l01/6_transformer.py) and `apply_rope` from Lecture 02; the demo also uses the Lecture 01 BPE tokenizer and `softmax`.

| File | What it implements |
|---|---|
| [l03/1_metrics.py](l03/1_metrics.py) | Log-softmax, token log-probabilities, perplexity, bits per byte |
| [l03/2_data.py](l03/2_data.py) | Mixture epochs, source sampling, concatenate-and-chunk, best-fit packing |
| [l03/3_long_context.py](l03/3_long_context.py) | RoPE with arbitrary frequencies, position interpolation, NTK-aware base, YaRN frequencies and attention factor |
| [l03/4_tiny_lm.py](l03/4_tiny_lm.py) | Word vocabulary, trainable fixed-window LM, weighted cross-entropy and its gradient, training loop, gradient checking |
| [l03/5_sft.py](l03/5_sft.py) | Chat template with loss mask, batching, generating a reply |
| [l03/6_lora.py](l03/6_lora.py) | LoRA layer with backward pass, adding adapters to a model, merging them |
| [l03/7_reward_model.py](l03/7_reward_model.py) | Bradley-Terry probability and loss, rankings to pairs, preference pairs, reward model with a scalar head |
| [l03/8_dpo.py](l03/8_dpo.py) | KL-regularized reward, optimal policy, implicit reward, DPO loss, gradient and training step |
| [demo.py](demo.py) | Bits per byte under two tokenizers, packing, context extension, then pretraining → SFT → LoRA → reward model → DPO on one tiny model |
| [tests/](tests/) | Unit, property-based and gradient-checking tests, including midterm questions III.4, III.9 and III.10 |

```bash
uv run python lectures/03-llm-training/demo.py
uv run pytest lectures/03-llm-training
```

## Exercises

See [EXERCISES.md](EXERCISES.md).

## Further reading

- Bengio et al., 2003. [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)
- Gao et al., 2020. [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027) (bits per byte)
- Brown et al., 2020. [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3 data mixture)
- Muennighoff et al., 2023. [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)
- Li et al., 2024. [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)
- Liu et al., 2024. [RegMix: Data Mixture as Regression for Language Model Pre-training](https://arxiv.org/abs/2407.01492)
- Chen et al., 2023. [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)
- Peng et al., 2023. [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
- Wei et al., 2022. [Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652) (instruction tuning)
- Hu et al., 2021. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Schulman et al., 2025. [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- Ouyang et al., 2022. [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT)
- Lambert et al., 2024. [RewardBench: Evaluating Reward Models for Language Modeling](https://arxiv.org/abs/2403.13787)
- Rafailov et al., 2023. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- Xu et al., 2024. [Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study](https://arxiv.org/abs/2404.10719)
- Shao et al., 2024. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO)
- DeepSeek-AI, 2025. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- Agarwal et al., 2023. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
- Lu and Thinking Machines Lab, 2025. [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Hinton et al., 2015. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- Shumailov et al., 2023. [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493) (model collapse)
- GLM-5 Team, 2026. [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) (the lecture's end-to-end example)
