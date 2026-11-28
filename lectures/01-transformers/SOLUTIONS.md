# Lecture 01: worked answers to the numeric exercises

Answers for the exercises in [EXERCISES.md](EXERCISES.md) that come down to a calculation. Try them first, then compare.

## 2. BPE by hand

Corpus: `low ×5, lower ×2, newest ×6, widest ×3`, each word ending in `</w>`.

Adjacent pair counts:

| Pair | Count |
|---|---|
| `e s`, `s t`, `t </w>` | 9 |
| `w e` | 8 |
| `l o`, `o w` | 7 |
| `e w`, `n e` | 6 |
| `w </w>` | 5 |
| `d e`, `i d`, `w i` | 3 |
| `e r`, `r </w>` | 2 |

Three pairs tie at 9, so the first merge depends on the tie-breaking rule. `BPETokenizer.train(corpus, 3).merges` gives:

1. `t` + `</w>` → `t</w>`
2. `s` + `t</w>` → `st</w>`
3. `e` + `st</w>` → `est</w>`

Breaking the tie in favor of `e s` first gives `es`, `est`, `est</w>`. Both orders end with the same token `est</w>`, which is the useful suffix shared by `newest` and `widest`.

## 3. Embedding size

128,000 · 4,096 = **524,288,000 parameters** (about 524M). If the output projection shares these weights, the model does not need a second matrix of the same size, so it saves about 524M parameters.

## 4. The √d_k factor

For independent entries with mean 0 and variance 1, each product qᵢkᵢ has mean 0 and variance 1, and the d_k terms are independent, so Var(q · k) = d_k. For d_k = 64 the standard deviation is **8**. Without scaling, the scores are spread so widely that softmax saturates towards a one-hot vector and its gradients become tiny.

## 5. Masked softmax

With a causal mask, every row sees only positions up to its own:

| Row | Result |
|---|---|
| 0 | [1, 0, 0] |
| 1 | softmax([1, 2]) = [0.269, 0.731, 0] |
| 2 | softmax([1, 2, 3]) = [0.090, 0.245, 0.665] |

## 7. Multi-head parameters

W_Q, W_K, W_V and W_O are each d_model × d_model: 4 · 512² = **1,048,576 weights**. The count does **not** depend on h, because the heads split d_model into h slices of size d_model / h.

## 8. Cross-attention shapes

Q comes from the decoder (3 tokens). K and V come from the encoder output (5 tokens). The attention matrix is **3 × 5**.

## 9. Label smoothing

With ε = 0.1 and V = 5, spreading ε uniformly over all classes gives the true class 1 − ε + ε/V = **0.92** and every other class ε/V = **0.02**. (Some implementations spread ε over the V − 1 wrong classes only, giving 0.9 and 0.025.)
