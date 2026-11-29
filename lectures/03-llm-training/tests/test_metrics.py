import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from l01.transformer import cross_entropy
from l03.metrics import bits_per_byte, log_softmax, perplexity, token_log_probs

logits_arrays = hnp.arrays(
    np.float64,
    hnp.array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=8),
    elements=st.floats(-50, 50),
)


@given(logits_arrays)
def test_log_softmax_rows_are_normalized_log_probabilities(logits):
    log_probs = log_softmax(logits)
    assert np.all(log_probs <= 1e-12)
    np.testing.assert_allclose(np.exp(log_probs).sum(axis=-1), 1.0)


def test_log_softmax_is_stable_for_huge_logits():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        log_probs = log_softmax(np.array([1000.0, 0.0, -1000.0]))
    np.testing.assert_allclose(log_probs, [0.0, -1000.0, -2000.0])


def test_token_log_probs_pick_the_target_column():
    logits = np.log(np.array([[0.7, 0.1, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]]))
    np.testing.assert_allclose(token_log_probs(logits, np.array([0, 3])), np.log([0.7, 0.25]))


def test_token_log_probs_accept_a_batch_dimension():
    logits = np.zeros((2, 3, 5))
    assert token_log_probs(logits, np.zeros((2, 3), dtype=int)).shape == (2, 3)


def test_mean_negative_log_prob_equals_lecture_01_cross_entropy():
    rng = np.random.default_rng(0)
    logits, targets = rng.normal(size=(6, 10)), rng.integers(0, 10, size=6)
    np.testing.assert_allclose(
        -token_log_probs(logits, targets).mean(), cross_entropy(logits, targets)
    )


def test_perplexity_of_a_uniform_model_is_the_vocabulary_size():
    assert np.isclose(perplexity(np.log(128_000)), 128_000)


def test_perplexity_of_a_perfect_model_is_one():
    assert perplexity(0.0) == 1.0


def test_bits_per_byte_matches_the_two_tokenizer_example():
    # 1,000 bytes of text: tokenizer A uses 250 tokens at 2.0 nats each,
    # tokenizer B uses 200 tokens at 2.4 nats each.
    a = bits_per_byte(2.0, num_tokens=250, num_bytes=1000)
    b = bits_per_byte(2.4, num_tokens=200, num_bytes=1000)
    assert round(a, 3) == 0.721
    assert round(b, 3) == 0.692
    assert b < a  # B compresses the text better despite a higher loss per token


def test_bits_per_byte_of_a_byte_level_model_is_the_loss_in_bits():
    assert np.isclose(bits_per_byte(np.log(2), num_tokens=10, num_bytes=10), 1.0)
