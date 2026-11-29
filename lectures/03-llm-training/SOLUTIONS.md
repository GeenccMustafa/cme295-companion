# Lecture 03: worked answers to the numeric exercises

Answers for the exercises in [EXERCISES.md](EXERCISES.md) that come down to a calculation. Try them first, then compare.

## 2. Cross-entropy and perplexity

Per-token losses: −ln 0.7 = 0.357, −ln 0.25 = 1.386, −ln 0.1 = 2.303.

- Loss: (0.357 + 1.386 + 2.303) / 3 = **1.349 nats**
- Perplexity: e^1.349 = **3.85**, as if the model were choosing between about four equally likely tokens
- Uniform model over 128,000 tokens: ln 128,000 = **11.76 nats**, perplexity 128,000

## 3. Bits per byte

| Tokenizer | Tokens | Loss per token | Total | BPB = total / (1,000 · ln 2) |
|---|---|---|---|---|
| A | 250 | 2.0 | 500 nats | **0.721** |
| B | 200 | 2.4 | 480 nats | **0.692** |

**B** predicts the text better: it needs fewer bits for the same bytes, even though its loss per token is higher.

## 4. Data mixtures

25% of 1T tokens is 250B math tokens drawn from 50B unique ones: 250 / 50 = **5 epochs**. Muennighoff et al. (2023) find that up to about 4 epochs of repetition is nearly as good as fresh data, and that the value of more repetition drops quickly after that. Lower the math share or find (or generate) more math data.

## 6. Context extension (4K → 16K, s = 4)

- Position interpolation: 10,000 / 4 = **2,500**. Neighboring tokens are now 1/4 of a position apart, so every pair's angle difference between them shrinks by 4×, the fast pairs included, which is what made nearby tokens easy to tell apart.
- NTK-aware base for d = 128: b′ = 10,000 · 4^(128/126) ≈ 10,000 · 4.089 ≈ **40,890**. The fastest pair (θ₀ = 1) is unchanged and the slowest is slowed by exactly 4.
- YaRN (d = 128, α = 1, β = 32): a pair is unchanged when it completes more than 32 full turns within 4,096 tokens. That holds for **pairs 0 to 20** (pair 20 turns about 36.7 times, pair 21 about 31.7). Pairs 46 to 63 turn less than once and are fully interpolated; pairs 21 to 45 are blended by the ramp.

## 10. LoRA (midterm III.9)

W₀ ∈ ℝ^(1024×512) maps 512 inputs to 1,024 outputs.

| Rank | A | B | Trainable | Share of W₀ (524,288) |
|---|---|---|---|---|
| 2 | 2 × 512 | 1024 × 2 | **3,072** | 0.59% |
| 16 | 16 × 512 | 1024 × 16 | **24,576** | 4.7% |

Going from rank 2 to 16 lets the update move along 8× more directions, and multiplies by 8 the adapter's weights, gradients and optimizer state. A higher rank is not guaranteed to be better: it can overfit a small dataset, and rank 2 may already capture the change the task needs.

## 11. Bradley-Terry (midterm III.4)

σ(2.0 − 0.5) = σ(1.5) = **0.818**, and σ(12.0 − 10.5) = σ(1.5) = **0.818** as well: only the difference of rewards enters the model. For the same reason a bias in the scalar head would cancel in every comparison and never receive a gradient.

## 12. KL penalty

With β = 0.2:

- A: 2.0 − 0.2 · 0.5 = **1.9**
- B: 2.6 − 0.2 · 4.0 = **1.8**

The objective prefers **A**, although B has the higher reward. With β = 0 it would prefer B (2.6 against 2.0), and nothing would stop the policy from drifting as far from the reference as it takes to exploit the reward model's mistakes (reward hacking), which also makes training unstable.

## 13. DPO (midterm III.10)

With β = 1 the loss is −log σ(m), where m = log(π(y_w)/π_ref(y_w)) − log(π(y_l)/π_ref(y_l)).

- Model A equals the reference: m = 0, loss = ln 2 = **0.693**.
- Model B: m = ln(0.10/0.20) − ln(0.025/0.10) = −0.693 + 1.386 = ln 2, so loss = −ln σ(ln 2) = −ln(2/3) = **0.405**.

**A** gives the chosen response more probability (0.20 against 0.10), yet **B** has the lower loss. DPO scores the ratio of the chosen to the rejected response relative to the reference: B's odds are 0.10 / 0.025 = 4, A's are 0.20 / 0.10 = 2. Nothing says y_w is B's most probable response; other responses may get more than 0.10.

## 15. GRPO advantages

Rewards (1, 0, 0, 1, 1): mean 0.6, standard deviation 0.490 (over the group, dividing by G).

- Correct answers: (1 − 0.6) / 0.490 = **+0.816**
- Wrong answers: (0 − 0.6) / 0.490 = **−1.225**

When every answer is correct (or every answer is wrong), all rewards equal the mean and the standard deviation is 0: every advantage is 0 (implementations add a small ε to the denominator), so the group gives no learning signal.

## 16. Distillation temperature

Logits [3.0, 2.5, 1.0, −1.0]:

| T | Soft targets |
|---|---|
| 1 | **[0.568, 0.345, 0.077, 0.010]** |
| 2 | **[0.438, 0.341, 0.161, 0.059]** |

A one-hot label only says which token is right. The soft targets also say that the second token is almost as plausible as the first and the last one nearly impossible, and a higher temperature makes those relative similarities easier for the student to learn from.
