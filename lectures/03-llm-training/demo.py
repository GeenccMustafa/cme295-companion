"""Walk through Lecture 03 and print every intermediate result.

The script measures loss in bits per byte under two tokenizers, packs
documents into training rows, stretches RoPE to a longer context, then
takes one tiny model through the whole training pipeline: pretraining,
supervised finetuning, a LoRA adapter, a reward model and DPO.

Run it from the repository root::

    uv run python lectures/03-llm-training/demo.py
"""

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01-transformers"))  # reused: l01
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02-large-language-models"))  # l02
sys.path.insert(0, str(Path(__file__).resolve().parent))

from l01.attention import softmax
from l01.tokenization import BPETokenizer
from l02.rope import rope_frequencies
from l03.data import best_fit_pack, concatenate_and_chunk, mixture_epochs
from l03.dpo import dpo_step, sequence_log_prob
from l03.long_context import ntk_aware_base, yarn_attention_factor, yarn_frequencies
from l03.lora import add_lora, merge_lora
from l03.metrics import bits_per_byte, perplexity
from l03.reward_model import PreferencePair, RewardModel, bradley_terry_probability
from l03.sft import pad_batch, render_chat, respond
from l03.tiny_lm import TinyLM, Vocabulary, fit

PRETRAINING = [
    "my teddy bear sits on the shelf next to a lamp .",
    "the little bear likes long books and warm tea .",
    "a teddy bear is stuffed with cotton and has soft fur .",
    "in the evening the bear reads poetry with his friends .",
    "children love a teddy bear because it feels safe and warm .",
    "most teddy bears are sewn from cotton or wool .",
]
WASHER = [("user", "is the washing machine safe for my teddy bear ?")]
ACTIVITY = [("user", "what can I do with my teddy bear today")]
FRIEND = [("user", "why do children love teddy bears")]
WASHER_SHORT, WASHER_GENTLE = (
    "no , wash it by hand .",
    "better not , a soft hand wash protects it .",
)
# Two demonstrations answer the washer question, so the SFT model is torn between them;
# preference tuning then decides which one it should prefer.
SFT_DATA = [
    [*WASHER, ("assistant", WASHER_SHORT)],
    [*WASHER, ("assistant", WASHER_GENTLE)],
    [*ACTIVITY, ("assistant", "read poetry together .")],
    [*FRIEND, ("assistant", "it feels safe and warm .")],
]
LORA_TASK = [
    [("user", "say hello"), ("assistant", "hello , cute teddy bear !")],
    [("user", "say goodbye"), ("assistant", "goodbye , cute teddy bear !")],
]
PREFERENCES = [
    (WASHER, WASHER_GENTLE, WASHER_SHORT),
    (ACTIVITY, "read poetry together .", "nothing , it is just a toy ."),
    (ACTIVITY, "build a blanket fort together .", "ignore it ."),
]


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n=== {title} ===")


def build_vocabulary() -> Vocabulary:
    """Collect every word used in this demo."""
    texts = [*PRETRAINING]
    texts += [content for conv in SFT_DATA + LORA_TASK for _, content in conv]
    texts += [text for prompt, good, bad in PREFERENCES for text in (prompt[0][1], good, bad)]
    return Vocabulary.build(texts)


def tokenizer_independent_loss() -> None:
    """Fit a bigram model on words and on BPE tokens; compare perplexity and BPB."""
    section("Loss per token depends on the tokenizer; bits per byte does not")
    text = " ".join(PRETRAINING)
    num_bytes = len(text.encode("utf-8"))
    words = Vocabulary.build([text], specials=("[PAD]",))
    bpe = BPETokenizer.train(text, num_merges=40)
    print(f"{'tokenizer':<10} {'tokens':>6} {'loss':>6} {'ppl':>6} {'BPB':>6}")
    for name, ids, vocab_size in [
        ("words", words.encode(text), len(words)),
        ("BPE", bpe.encode(text), len(bpe.vocab) + 1),
    ]:
        model = TinyLM(vocab_size, context_size=1, seed=0)  # a bigram model: too small to memorize
        loss = fit(model, np.array(ids), steps=300, lr=1.0)[-1]
        bpb = bits_per_byte(loss, len(ids), num_bytes)
        print(f"{name:<10} {len(ids):>6} {loss:>6.3f} {perplexity(loss):>6.2f} {bpb:>6.3f}")
    print("(training-set numbers: the point is the units, not the values)")


def data_mixture_and_packing(vocab: Vocabulary) -> None:
    """Show source repetition in a mixture and compare the two packing strategies."""
    section("Data mixtures")
    weights = np.array([0.60, 0.22, 0.08, 0.08, 0.03])
    unique = np.array([410, 19, 12, 55, 3]) * 1e9
    names = ["Common Crawl", "WebText2", "Books1", "Books2", "Wikipedia"]
    reported = [0.44, 2.9, 1.9, 0.43, 3.4]
    epochs = mixture_epochs(weights, total_tokens=300e9, unique_tokens=unique)
    print(f"{'GPT-3 source':<13} {'weight':>6} {'epochs':>6} {'reported':>8}")
    for name, w, e, r in zip(names, weights, epochs, reported, strict=True):
        print(f"{name:<13} {w:>6.0%} {e:>6.2f} {r:>8.2f}")
    print("(weights * 300B / size; the reported column is Table 2.2, whose rounded weights")
    print(" sum to 101%, so the two do not match exactly)")

    section("Packing documents into rows of 16 tokens")
    docs = [vocab.encode(s) for s in PRETRAINING]
    bos, eos, pad = vocab.id("[BOS]"), vocab.id("[EOS]"), vocab.pad_id
    chunks = concatenate_and_chunk(docs, 16, bos, eos)
    tokens, mask = best_fit_pack(docs, 16, bos, eos, pad)
    print(f"concatenate-and-chunk: {len(chunks)} rows, no padding, rows start mid-document")
    print(
        f"best-fit packing:      {len(tokens)} rows, {1 - mask.mean():.0%} padding, documents whole"
    )
    print("first best-fit row:", vocab.decode(tokens[0]))


def context_extension() -> None:
    """Compare how PI, NTK-aware scaling and YaRN slow each RoPE pair down."""
    section("Stretching a 4K RoPE model to 16K (head dim 64, s = 4)")
    base = rope_frequencies(64)
    ntk = rope_frequencies(64, ntk_aware_base(10000.0, 4.0, 64))
    yarn = yarn_frequencies(64, 4.0, 4096)
    print(f"{'pair':>4} {'turns in 4K':>12} {'PI':>5} {'NTK':>5} {'YaRN':>5}")
    for i in [0, 8, 12, 16, 20, 24, 31]:
        turns = 4096 * base[i] / (2 * np.pi)
        print(
            f"{i:>4} {turns:>12.1f} {4.0:>5.2f} {base[i] / ntk[i]:>5.2f} {base[i] / yarn[i]:>5.2f}"
        )
    print(
        "slowdown factor per pair; YaRN also scales q and k by", f"{yarn_attention_factor(4.0):.3f}"
    )


def pretrain(vocab: Vocabulary) -> TinyLM:
    """Pretrain on concatenated-and-chunked text, then show the base model's behaviour."""
    section("Pretraining")
    docs = [vocab.encode(s) for s in PRETRAINING]
    rows = concatenate_and_chunk(docs, 16, vocab.id("[BOS]"), vocab.id("[EOS]"))
    model = TinyLM(len(vocab), context_size=4, seed=0)
    losses = fit(model, rows, steps=300, lr=1.0)
    print(f"loss {losses[0]:.2f} -> {losses[-1]:.2f} (log V = {np.log(len(vocab)):.2f})")
    print("base model, asked about the washer:", respond(model, vocab, WASHER, rng()))
    return model


def supervised_finetuning(model: TinyLM, vocab: Vocabulary) -> TinyLM:
    """Finetune on conversations, training only on the assistant's tokens."""
    section("Supervised finetuning with loss masking")
    rendered = [render_chat(conv, vocab) for conv in SFT_DATA]
    ids, mask = pad_batch([r[0] for r in rendered], [r[1] for r in rendered], vocab.pad_id)
    print("trained tokens:", vocab.decode(ids[0][mask[0] == 1]))
    sft = copy.deepcopy(model)
    losses = fit(sft, ids, steps=300, lr=1.0, loss_mask=mask)
    print(f"SFT loss {losses[0]:.2f} -> {losses[-1]:.3f}")
    for prompt in (WASHER, ACTIVITY, FRIEND):
        print(f"  {prompt[0][1]!r} -> {respond(sft, vocab, prompt, rng())!r}")
    print("  (the washer question has two demonstrations; the DPO section shows the tie)")
    return sft


def lora_adapter(sft: TinyLM, vocab: Vocabulary) -> None:
    """Teach a new task with a rank-2 adapter and compare trainable weights."""
    section("LoRA: a new task with a rank-2 adapter")
    rendered = [render_chat(conv, vocab) for conv in LORA_TASK]
    ids, mask = pad_batch([r[0] for r in rendered], [r[1] for r in rendered], vocab.pad_id)
    adapted = add_lora(sft, rank=2)
    losses = fit(adapted, ids, steps=300, lr=1.0, loss_mask=mask)
    full = sum(p.size for p in sft.trainable_parameters().values())
    print(f"trainable weights: {adapted.num_trainable_parameters()} of {full}")
    print(f"loss {losses[0]:.2f} -> {losses[-1]:.3f}")
    for conv in LORA_TASK:
        print(f"  {conv[0][1]!r} -> {respond(adapted, vocab, conv[:1], rng())!r}")
    print(
        "  without the adapter the model still answers:", repr(respond(sft, vocab, ACTIVITY, rng()))
    )
    merged = merge_lora(adapted)
    same = np.allclose(merged(ids[0]), adapted(ids[0]))
    print("merged adapter gives the same logits:", same)


def preference_pairs(vocab: Vocabulary) -> list[PreferencePair]:
    """Render every (prompt, chosen, rejected) triple."""
    return [PreferencePair.from_chat(p, good, bad, vocab) for p, good, bad in PREFERENCES]


def reward_modelling(sft: TinyLM, vocab: Vocabulary) -> None:
    """Fit a scalar head on the frozen SFT model with the Bradley-Terry loss."""
    section("Reward model (Bradley-Terry)")
    rm = RewardModel(sft)
    pairs = preference_pairs(vocab)
    losses = rm.fit(pairs, steps=300, lr=1.0)
    print(f"loss {losses[0]:.3f} (log 2) -> {losses[-1]:.3f}")
    for (_, good, bad), pair in zip(PREFERENCES, pairs, strict=True):
        r_w, r_l = rm(pair.chosen), rm(pair.rejected)
        p = bradley_terry_probability(r_w, r_l)
        print(f"  r({good!r}) = {r_w:+.2f}, r({bad!r}) = {r_l:+.2f}, P(chosen) = {p:.2f}")


def first_token_probs(model: TinyLM, vocab: Vocabulary) -> str:
    """Probability of the first word of each washer answer."""
    ids = render_chat(WASHER, vocab)[0] + [vocab.id("[assistant]")]
    probs = softmax(model(np.array(ids))[-1])
    return ", ".join(f"P({w!r}) = {probs[vocab.id(w)]:.2f}" for w in ("no", "better"))


def direct_preference_optimization(sft: TinyLM, vocab: Vocabulary) -> None:
    """Run DPO from the SFT model and watch it settle on the preferred washer answer."""
    section("DPO")
    pairs = preference_pairs(vocab)
    policy = copy.deepcopy(sft)
    print("SFT model:", first_token_probs(policy, vocab))
    losses = [dpo_step(policy, sft, pairs, beta=0.1, lr=1.0) for _ in range(100)]
    print(f"DPO loss {losses[0]:.3f} (log 2) -> {losses[-1]:.3f}")
    print("DPO model:", first_token_probs(policy, vocab))
    washer = pairs[0]
    for label, ids, mask in [
        ("chosen", washer.chosen, washer.chosen_mask),
        ("rejected", washer.rejected, washer.rejected_mask),
    ]:
        ratio = sequence_log_prob(policy, ids, mask) - sequence_log_prob(sft, ids, mask)
        print(f"  log pi/pi_ref of the {label} answer: {ratio:+.2f}")
    print("DPO answer:", repr(respond(policy, vocab, WASHER, rng())))


def rng() -> np.random.Generator:
    """Fresh generator, so each printed sample is reproducible on its own."""
    return np.random.default_rng(0)


def main() -> None:
    """Run every section of the demo."""
    vocab = build_vocabulary()
    tokenizer_independent_loss()
    data_mixture_and_packing(vocab)
    context_extension()
    model = pretrain(vocab)
    sft = supervised_finetuning(model, vocab)
    lora_adapter(sft, vocab)
    reward_modelling(sft, vocab)
    direct_preference_optimization(sft, vocab)


if __name__ == "__main__":
    main()
