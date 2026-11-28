# Lecture 02: worked answers to the numeric exercises

Answers for the exercises in [EXERCISES.md](EXERCISES.md) that come down to a calculation. Try them first, then compare.

## 2. Training compute

- C ≈ 6·N·D = 6 · 7·10⁹ · 2·10¹² = **8.4·10²² FLOPs**
- Chinchilla-style budget: 20 · 7·10⁹ = **1.4·10¹¹ tokens** (140B)
- The 2T-token model sees about **14.3×** more data than that. Labs over-train on purpose because inference cost depends on model size, not on training tokens: a smaller model trained longer is cheaper to serve.

## 4. Routing collapse (N = 4)

The loss is N · Σ fᵢ Pᵢ.

- Uniform routing: fᵢ = Pᵢ = 1/4, so N · 4 · (1/16) = **1** (the minimum).
- Everything to expert 0: f₀ = P₀ = 1, so N · 1 = **4** (the maximum, equal to N).

## 8. KV cache size

Per token: 2 (K and V) · 40 layers · 8 heads · 128 dims · 2 bytes = 163,840 bytes.
For 64K = 65,536 tokens:

| KV heads | Cache size |
|---|---|
| 8 (GQA) | **10 GiB** |
| 32 (MHA) | **40 GiB** |
| 1 (MQA) | **1.25 GiB** |

## 9. Normalization of x = [1, 2, 3, 6]

- mean = 3, variance = 3.5, std ≈ 1.8708
- LayerNorm: **[-1.069, -0.535, 0, 1.604]**
- RMSNorm: rms = √12.5 ≈ 3.5355, so **[0.283, 0.566, 0.849, 1.697]**

RMSNorm skips the mean subtraction, so its output is not centered.

## 10. Top-p filtering

Sorted probabilities: soft 0.60, brown 0.25, small 0.10, worn 0.05. The cumulative sum reaches 0.85 ≥ 0.8 after two tokens, so **soft and brown** survive.

## 11. Greedy vs beam search

- Greedy: picks a (0.6), then u or v (tie at 0.5), giving **a u** with probability 0.30.
- Most probable two-token sequence: **b u** with 0.4 · 0.9 = 0.36.
- Beam search with 2 beams keeps a and b after step one. At step two the candidates score au 0.30, av 0.30, bu 0.36, bv 0.04, so it finds **b u**, which greedy misses.
