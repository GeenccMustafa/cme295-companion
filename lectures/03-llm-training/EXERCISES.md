# Lecture 03 exercises

Pen-and-paper questions first, then coding tasks that extend the code in [l03/](l03/). Many concept answers can be checked with the code.

## Concepts

1. **Teacher forcing.** During pretraining on "my bear reads a book", what context does the model condition on when it predicts "reads"? Why can every position of a sequence be trained in parallel, while generation is sequential?

2. **Cross-entropy and perplexity.** A model gives the correct next token probabilities 0.7, 0.25 and 0.1. Compute the loss and the perplexity, and check them with `token_log_probs` and `perplexity`. What is the loss of a uniform model over 128,000 tokens?

3. **Bits per byte.** The same 1,000-byte text is split into 250 tokens by tokenizer A (loss 2.0 nats per token) and into 200 tokens by tokenizer B (loss 2.4). Which model predicts the text better? Check with `bits_per_byte`.

4. **Data mixtures.** A 1T-token run draws 25% of its tokens from math, but only 50B unique math tokens exist. How many epochs of math does the model see? What does the data-constrained scaling study suggest about this? Check with `mixture_epochs`.

5. **Packing.** Why is concatenate-and-chunk a good default for pretraining, and best-fit packing a better fit for long-context midtraining? When two documents share a row, what can the second one "see" of the first, and how could an attention mask prevent it?

6. **Context extension.** A 4K model is extended to 16K with position interpolation. Which position does token 10,000 get? Why does interpolation make neighbouring tokens harder to tell apart? Compute the NTK-aware base for d = 128 and s = 4, and say which coordinate pairs YaRN leaves unchanged. Check with `interpolate_positions`, `ntk_aware_base` and `yarn_frequencies`.

7. **Base versus instruct.** A model reaches a low pretraining loss but answers a question about washing a teddy bear with facts about what teddy bears are made of. Why does low loss not make it a helpful assistant, and what does SFT change?

8. **Few-shot versus SFT.** What is the difference between putting examples in the prompt and finetuning on them? Which one changes the weights?

9. **Loss masking.** What would the model learn if the SFT loss also covered the user's turns? Render a two-turn conversation with `render_chat` and mark which tokens are trained.

10. **LoRA (midterm III.9).** A frozen weight W₀ ∈ ℝ^(1024×512) gets a rank-2 adapter. Give the shapes of A and B and the number of trainable parameters. What changes, in flexibility and in memory, when the rank goes from 2 to 16? Is a higher rank always better?

11. **Bradley-Terry (midterm III.4).** Rewards 2.0 and 0.5 give a preference probability of 0.818. What do 12.0 and 10.5 give, and why? Why does the reward model's scalar head need no bias?

12. **KL penalty.** Response A has reward 2.0 and log-ratio 0.5 against the reference; response B has reward 2.6 and log-ratio 4.0. With β = 0.2, which does the RLHF objective prefer? What could go wrong with β = 0?

13. **DPO (midterm III.10).** The reference gives the chosen response probability 0.20 and the rejected one 0.10, and β = 1. Model A equals the reference; model B gives 0.10 and 0.025. Compute both DPO losses. Which model gives the chosen response more probability, and which has the lower loss? Check with `dpo_loss`.

14. **Off-policy and on-policy (midterm III.7).** A small model is finetuned on stories written by a larger teacher. Is that on-policy or off-policy for the student? How does on-policy distillation combine the advantages of SFT (dense signal) and RL (data from the model itself)?

15. **GRPO advantages.** A group of G = 5 answers to the same question gets verifiable rewards (1, 0, 0, 1, 1). Compute the group-relative advantages (r − mean) / std. What happens when every answer in a group is correct?

16. **Distillation temperature.** Teacher logits are [3.0, 2.5, 1.0, −1.0]. Compute the soft targets at T = 1 and T = 2 with `l02.decoding.temperature_softmax`. What does the student learn from soft targets that a one-hot label cannot teach?

## Coding

1. **Document masking.** In packed rows the window of [4_tiny_lm.py](l03/4_tiny_lm.py) can reach back into the previous document. Add an option that replaces every token before the current document's `[BOS]` with `[PAD]`, and test that the logits of a document no longer depend on its neighbour.

2. **AdamW.** Replace `sgd_step` with an AdamW optimizer (first and second moments, bias correction, decoupled weight decay). Compare the number of steps needed to reach a given loss in the demo, and count the extra memory per weight.

3. **Learning-rate schedules.** Implement linear warmup followed by cosine decay, and the warmup-stable-decay (WSD) schedule. Plot both and train the tiny model with each.

4. **YaRN inside attention.** Let `l02.attention.GroupedQueryAttention` take a frequency vector, use `apply_rotary`, and scale queries and keys by `yarn_attention_factor`. Test that with the default frequencies nothing changes.

5. **rsLoRA.** Add a `use_rslora` option that scales the update by α/√r instead of α/r. Train adapters of rank 2 to 64 with both scalings and compare how stable the learning rate is across ranks.

6. **Quantized base weights.** Quantize the frozen weights of a `LoRALinear` to 4 bits (a uniform grid per row is enough) and train the adapter on top, in the spirit of QLoRA. Measure the loss gap to the full-precision base.

7. **Rejection sampling finetuning.** Sample K replies per prompt from the SFT model at temperature 1, score them with `RewardModel`, and finetune on the best one (as in Llama 2's rejection sampling stage).

8. **Best-of-N.** Use the reward model at inference: sample N replies and return the highest-scoring one. Plot the average reward against N.

9. **SimPO.** Implement the SimPO loss (length-normalized log-probability as the reward, no reference model, a target margin γ) next to `dpo_loss`, and compare which answers each method prefers on the demo's preference pairs.

10. **GRPO advantage.** Write `group_advantages(rewards)` and a verifiable reward for a tiny arithmetic task, as a preview of Lecture 04.

11. **Knowledge distillation.** Distill a larger `TinyLM` into a smaller one with the soft-target loss at temperature T, scaled by T² as in Hinton et al. (2015). Compare forward and reverse KL as the distillation loss.

12. **On-policy distillation.** Let the student sample a reply, score every token with the teacher's log-probabilities, and minimize the per-token reverse KL on the student's own samples.
