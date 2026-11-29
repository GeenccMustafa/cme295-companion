import numpy as np
import pytest

from l03.metrics import token_log_probs
from l03.sft import pad_batch, render_chat, render_prompt, respond
from l03.tiny_lm import TinyLM, Vocabulary, fit, language_model_loss

CONVERSATIONS = [
    [
        ("user", "is the washing machine safe for my teddy bear ?"),
        ("assistant", "no , wash it by hand ."),
    ],
    [("user", "what can I do with my teddy bear today"), ("assistant", "read poetry together .")],
    [("user", "is my teddy bear cute"), ("assistant", "yes , very cute .")],
]
VOCAB = Vocabulary.build(content for conv in CONVERSATIONS for _, content in conv)


def test_render_chat_masks_everything_but_the_assistant_turn():
    ids, mask = render_chat(CONVERSATIONS[2], VOCAB)
    tokens = VOCAB.decode(ids).split()
    assert (
        tokens == "[BOS] [user] is my teddy bear cute [assistant] yes , very cute . [EOS]".split()
    )
    trained = [t for t, m in zip(tokens, mask, strict=True) if m]
    assert trained == ["yes", ",", "very", "cute", ".", "[EOS]"]


def test_multi_turn_conversations_train_on_every_assistant_turn():
    conv = [
        ("user", "is my teddy bear cute"),
        ("assistant", "yes ."),
        ("user", "very"),
        ("assistant", "yes ."),
    ]
    ids, mask = render_chat(conv, VOCAB)
    assert sum(mask) == 6  # "yes . [EOS]" twice
    assert VOCAB.decode(ids).count("[EOS]") == 2


def test_unknown_roles_are_rejected():
    with pytest.raises(ValueError):
        render_chat([("system", "be nice")], VOCAB)


def test_prompt_ends_with_the_assistant_tag():
    prompt = render_prompt(CONVERSATIONS[0][:1], VOCAB)
    assert VOCAB.decode(prompt).endswith("? [assistant]")


def test_pad_batch_pads_ids_and_never_trains_on_padding():
    rendered = [render_chat(c, VOCAB) for c in CONVERSATIONS]
    ids, mask = pad_batch([r[0] for r in rendered], [r[1] for r in rendered], VOCAB.pad_id)
    lengths = [len(r[0]) for r in rendered]
    assert ids.shape == (3, max(lengths))
    for row, n in enumerate(lengths):
        assert np.all(ids[row, n:] == VOCAB.pad_id)
        assert np.all(mask[row, n:] == 0)


def test_sft_loss_is_the_mean_negative_log_prob_of_assistant_tokens():
    ids, mask = render_chat(CONVERSATIONS[0], VOCAB)
    ids, mask = np.array(ids), np.array(mask)
    model = TinyLM(len(VOCAB), seed=0)
    loss, _ = language_model_loss(model, ids, mask)
    log_probs = token_log_probs(model(ids[:-1]), ids[1:])
    assert np.isclose(loss, -log_probs[mask[1:] == 1].mean())


def test_sft_teaches_the_model_to_answer_each_prompt():
    rendered = [render_chat(c, VOCAB) for c in CONVERSATIONS]
    ids, mask = pad_batch([r[0] for r in rendered], [r[1] for r in rendered], VOCAB.pad_id)
    model = TinyLM(len(VOCAB), context_size=4, seed=0)
    fit(model, ids, steps=300, lr=1.0, loss_mask=mask)
    rng = np.random.default_rng(0)
    for conv in CONVERSATIONS:
        assert respond(model, VOCAB, conv[:1], rng) == conv[1][1]
