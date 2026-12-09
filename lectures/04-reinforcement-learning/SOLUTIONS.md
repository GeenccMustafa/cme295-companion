# Lecture 04: worked answers to the numeric exercises

Answers for the exercises in [EXERCISES.md](EXERCISES.md) that come down to a calculation. Try them first, then compare.

## 3. Baselines (midterm IV.3)

The policy is uniform over the two stories, so ∇ log π(story 1) = (0.5, −0.5) and ∇ log π(story 2) = (−0.5, 0.5).

- Exact gradient: π ⊙ (R − R̄) = 0.5 · (8 − 7, 6 − 7) = **(0.5, −0.5)**
- No baseline, first coordinate: 8 · 0.5 = 4 or 6 · (−0.5) = −3, each with probability 1/2. Mean 0.5, variance 3.5² = **12.25**
- Baseline 7: (8 − 7) · 0.5 = 0.5 or (6 − 7) · (−0.5) = 0.5. Variance **0**: every sample gives the exact gradient

The baseline does not change the mean because E[∇ log π] = ∇ Σ π = ∇ 1 = 0, so E[b ∇ log π] = 0 for any constant b.

## 4. Importance sampling (midterm IV.5)

ρ = 0.3 / 0.2 = **1.5**. With A = +1 and ε = 0.2: J = min(1.5 · 1, 1.2 · 1) = **1.2**, the clipped term. It does not depend on θ, so the **gradient is 0**: this token has already moved far enough in the direction its advantage favours.

## 5. Clipping (midterm IV.9)

clip(1.4, 0.8, 1.2) = 1.2 and clip(0.6, 0.8, 1.2) = 0.8.

| ρ | A | ρA | clip(ρ)A | J | Selected | Local incentive |
|---|---|---|---|---|---|---|
| 1.4 | +2 | 2.8 | 2.4 | **2.4** | clipped | **neither** (flat) |
| 1.4 | −2 | −2.8 | −2.4 | **−2.8** | unclipped | **decrease ρ** (slope −2) |
| 0.6 | +2 | 1.2 | 1.6 | **1.2** | unclipped | **increase ρ** (slope +2) |
| 0.6 | −2 | −1.2 | −1.6 | **−1.6** | clipped | **neither** (flat) |

The incentive disappears only once ρ has moved *in the direction the advantage favours*; a ratio that moved the wrong way is pulled back. Clipping does **not** enforce 0.8 ≤ ρ ≤ 1.2: it only removes the surrogate's incentive. Shared weights and the other tokens of the batch can still push a ratio outside the interval.

## 6. Value function (midterm IV.4)

Values before "In", "the", "box", ".": 0.5, 0.6, 0.7, 0.95; the value after the last token is the reward, 1.

| Token | λ = 0: V(next) − V(now) | λ = 1: R − V(now) |
|---|---|---|
| In | 0.6 − 0.5 = **+0.10** | **+0.50** |
| the | 0.7 − 0.6 = **+0.10** | **+0.40** |
| box | 0.95 − 0.7 = **+0.25** | **+0.30** |
| . | 1 − 0.95 = **+0.05** | **+0.05** |

With λ = 0 each token is credited with the change in expected reward it caused: "box" made the answer correct. With λ = 1 every token gets the full remaining return minus its baseline, as in REINFORCE with a per-token baseline.

## 8. Estimating the KL

KL(π ‖ π_ref) = 0.5 ln(0.5/0.4) + 0.3 ln(0.3/0.4) + 0.2 ln 1 = 0.1116 − 0.0863 = **0.0253**.

With u = π_ref(y)/π(y):

| Token (π, π_ref) | k₁ = −ln u | k₂ = ½ (ln u)² | k₃ = u − 1 − ln u |
|---|---|---|---|
| 1 (0.5, 0.4) | 0.2231 | 0.0249 | 0.0231 |
| 2 (0.3, 0.4) | **−0.2877** | 0.0414 | 0.0457 |
| 3 (0.2, 0.2) | 0 | 0 | 0 |
| Mean under π | **0.0253** | 0.0249 | **0.0253** |

k₁ and k₃ are unbiased; k₂ is slightly biased. k₁ is negative for token 2, while k₂ and k₃ are never negative. k₃ also has a much smaller spread than k₁ (std 0.016 against 0.22 in the demo).

## 10. Group advantages (midterm IV.7 and IV.10)

- Group (8, 10): mean 9, so reward 8 has a **negative** advantage. Group (2, 4): mean 3, so reward 4 has a **positive** advantage (answer D). Advantages compare responses to the same prompt only.
- Group (1, 1, 0, 0): R̄ = **0.5**, s_R = √(¼ · 4 · 0.25) = **0.5**, advantages **(1, 1, −1, −1)**.

No: every token of response 2 gets +1, its false intermediate claim included, exactly like the valid steps of response 1.

## 11. Length bias

G = 2, lengths 10 and 100, A = −1 for both.

| Normalization | Weight per token (10 / 100 tokens) | Push on each token (× A) |
|---|---|---|
| GRPO, 1/(G\|oᵢ\|) | 0.05 / 0.005 | −0.05 / **−0.005** |
| DAPO, 1/Σ\|oⱼ\| | 0.00909 / 0.00909 | −0.00909 / −0.00909 |
| Dr. GRPO, 1/(G · 128) | 0.00391 / 0.00391 | −0.00391 / −0.00391 |

Under GRPO each wrong response costs −0.5 in total whatever its length, so every token of the long one is penalized 10× less. Once the model cannot fix its wrong answers, making them longer still raises the objective, and response length grows while accuracy plateaus.

## 12. Difficulty bias

| Question | Rewards | Mean | Std | Advantage of a correct sample, with std | Without std |
|---|---|---|---|---|---|
| Hard | 1 of 8 | 0.125 | 0.331 | **2.65** | **0.875** |
| Medium | 4 of 8 | 0.5 | 0.5 | **1.00** | **0.5** |

Dividing by the standard deviation inflates the updates of questions whose groups are almost all right or almost all wrong (a small std), so very easy and very hard questions get more weight than their signal deserves. Dr. GRPO drops the division.

## 13. Clip-higher

The clipped objective stops encouraging a token once π_θ > (1 + ε) π_old.

| π_old | ε = 0.2 | ε_high = 0.28 |
|---|---|---|
| 0.01 | 0.012 | 0.0128 |
| 0.5 | 0.6 | 0.64 |

A likely token can gain 0.1 to 0.14 of probability per batch, an unlikely one only 0.002 to 0.0028. Raising only the upper bound lets rare but good tokens grow faster, which keeps the policy's entropy from collapsing; the lower bound stays at 0.2 so that bad tokens are not pushed to zero too fast.

## 15. Forward and reverse KL (midterm IV.6)

Teacher T = (0.5, 0.5, 10⁻⁶).

| Student | Reverse KL(S ‖ T) | Forward KL(T ‖ S) |
|---|---|---|
| A (0.45, 0.45, 0.10): mass where the teacher has none | **1.056** | 0.105 |
| B (0.98, 0.01, 0.01): misses a teacher mode | 0.712 | **1.620** |

The reverse KL is weighted by the student, so 10% of mass on a token the teacher considers impossible (log ratio ≈ 11.5) is what costs most (answer A of the midterm). The forward KL is weighted by the teacher, so missing a mode costs most. Fitting one Gaussian to two modes in the demo: the forward KL puts it between them (μ = 5, σ = 5, mode covering), the reverse KL on one of them (μ = 2, σ = 0.7, mode seeking).
