import numpy as np
import pytest

from l01.transformer import cross_entropy
from l03.tiny_lm import (
    SPECIAL_TOKENS,
    TinyLM,
    Vocabulary,
    cross_entropy_and_grad,
    fit,
    generate,
    language_model_loss,
)

CORPUS = "the bear reads a book . the bear drinks tea . a bear reads poetry ."


def numerical_gradients(model, loss_fn, eps=1e-6):
    """Central finite differences of loss_fn() with respect to every trainable weight."""
    grads = {}
    for name, param in model.trainable_parameters().items():
        grad = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            plus = loss_fn()
            param[idx] = old - eps
            minus = loss_fn()
            param[idx] = old
            grad[idx] = (plus - minus) / (2 * eps)
        grads[name] = grad
    return grads


def small_model(**kwargs):
    return TinyLM(vocab_size=7, context_size=2, d_embed=3, d_hidden=5, seed=0, **kwargs)


def test_vocabulary_puts_special_tokens_first_and_round_trips():
    vocab = Vocabulary.build([CORPUS])
    assert vocab.tokens[: len(SPECIAL_TOKENS)] == SPECIAL_TOKENS
    assert vocab.pad_id == 0
    assert vocab.decode(vocab.encode(CORPUS)) == CORPUS
    assert vocab.encode("[user] the bear")[0] == vocab.id("[user]")


def test_logits_have_one_row_per_position_with_and_without_a_batch():
    model = small_model()
    assert model(np.array([1, 2, 3])).shape == (3, 7)
    assert model(np.array([[1, 2, 3], [4, 5, 6]])).shape == (2, 3, 7)


def test_each_position_sees_the_previous_tokens_most_recent_first():
    model = TinyLM(vocab_size=10, context_size=3, pad_id=0)
    windows = model.windows(np.array([5, 6, 7, 8]))
    np.testing.assert_array_equal(windows, [[5, 0, 0], [6, 5, 0], [7, 6, 5], [8, 7, 6]])


def test_predictions_ignore_future_tokens_and_tokens_outside_the_context():
    model = TinyLM(vocab_size=10, context_size=2, seed=1)
    a, b = np.array([1, 2, 3, 4, 5]), np.array([9, 2, 3, 4, 9])
    # position 2 sees tokens 3 and 2 in both; token 0 is out of reach, token 4 is in the future
    np.testing.assert_allclose(model(a)[2], model(b)[2])


def test_cross_entropy_matches_lecture_01_and_its_gradient_is_softmax_minus_one_hot():
    rng = np.random.default_rng(0)
    logits, targets = rng.normal(size=(5, 6)), rng.integers(0, 6, size=5)
    loss, dlogits = cross_entropy_and_grad(logits, targets)
    assert np.isclose(loss, cross_entropy(logits, targets))
    probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(dlogits, (probs - np.eye(6)[targets]) / 5)


def test_weighted_cross_entropy_ignores_positions_with_zero_weight():
    rng = np.random.default_rng(0)
    logits, targets = rng.normal(size=(4, 6)), rng.integers(0, 6, size=4)
    weights = np.array([0.0, 1.0, 1.0, 0.0])
    loss, dlogits = cross_entropy_and_grad(logits, targets, weights)
    assert np.isclose(loss, cross_entropy(logits[1:3], targets[1:3]))
    assert np.all(dlogits[[0, 3]] == 0)


def test_all_zero_weights_are_rejected():
    with pytest.raises(ValueError):
        cross_entropy_and_grad(np.zeros((2, 3)), np.array([0, 1]), np.zeros(2))


@pytest.mark.parametrize("with_mask", [False, True])
def test_backpropagation_matches_finite_differences(with_mask):
    model = small_model()
    ids = np.array([[1, 4, 2, 6, 3, 5], [2, 2, 0, 1, 6, 4]])
    mask = np.array([[0, 0, 1, 1, 1, 0], [1, 1, 1, 0, 1, 1]]) if with_mask else None
    _, grads = language_model_loss(model, ids, mask)
    expected = numerical_gradients(model, lambda: language_model_loss(model, ids, mask)[0])
    assert grads.keys() == expected.keys()
    for name in grads:
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-5, atol=1e-8, err_msg=name)


def test_frozen_embeddings_get_no_gradient():
    model = small_model()
    model.train_embedding = False
    _, grads = language_model_loss(model, np.array([1, 2, 3, 4]))
    assert "embedding" not in grads


def test_a_batch_loss_averages_over_all_target_tokens():
    model = small_model()
    rows = np.array([[1, 2, 3, 4], [5, 6, 1, 2]])
    batch_loss, _ = language_model_loss(model, rows)
    row_losses = [language_model_loss(model, row)[0] for row in rows]
    assert np.isclose(batch_loss, np.mean(row_losses))


def test_training_starts_near_log_v_and_memorizes_a_tiny_corpus():
    vocab = Vocabulary.build([CORPUS])
    ids = np.array(vocab.encode(CORPUS))
    model = TinyLM(len(vocab), context_size=3, seed=0)
    losses = fit(model, ids, steps=300, lr=1.0)
    assert abs(losses[0] - np.log(len(vocab))) < 1.0
    assert losses[-1] < 0.3 * losses[0]
    assert losses[-1] < losses[150]


def test_generation_stops_at_the_stop_token_and_respects_the_budget():
    model = small_model()
    rng = np.random.default_rng(0)
    out = generate(model, [1, 2], max_new_tokens=5, rng=rng)
    assert len(out) == 7 and out[:2] == [1, 2]
    greedy = generate(model, [1, 2], max_new_tokens=50, rng=rng, temperature=0.0, stop_id=None)
    first = greedy[2]
    stopped = generate(model, [1, 2], max_new_tokens=50, rng=rng, temperature=0.0, stop_id=first)
    assert stopped == [1, 2, first]
