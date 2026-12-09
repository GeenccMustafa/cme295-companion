import numpy as np

from l03.metrics import log_softmax
from l03.tiny_lm import TinyLM, numerical_gradients
from l04.rollout import (
    Rollout,
    ascent_step,
    pad,
    response_log_probs,
    sample_rollouts,
    weighted_log_prob_grads,
)


def small_model(seed=0):
    return TinyLM(vocab_size=6, context_size=2, d_embed=3, d_hidden=4, seed=seed)


def test_scoring_in_one_pass_equals_scoring_token_by_token():
    model = small_model()
    rollout = Rollout(np.array([1, 4, 2, 5, 3]), prompt_len=2)
    expected = [
        log_softmax(model(rollout.ids[:t])[-1])[rollout.ids[t]] for t in range(2, rollout.ids.size)
    ]
    np.testing.assert_allclose(response_log_probs(model, rollout), expected)


def test_rollouts_keep_the_prompt_and_stop_after_the_stop_token():
    model = small_model()
    rollouts = sample_rollouts(model, [1, 3], 20, np.random.default_rng(0), 6, stop_id=2)
    for r in rollouts:
        np.testing.assert_array_equal(r.ids[:2], [1, 3])
        assert 1 <= r.response.size <= 6
        assert 2 not in r.response[:-1]
        assert r.response.size == 6 or r.response[-1] == 2


def test_rollouts_at_positive_temperature_differ():
    rollouts = sample_rollouts(small_model(), [1], 8, np.random.default_rng(0), 4)
    assert len({tuple(r.response) for r in rollouts}) > 1


def test_weighted_log_prob_gradients_match_finite_differences():
    model = small_model(seed=1)
    rollout = Rollout(np.array([1, 4, 2, 5, 3, 3]), prompt_len=3)
    weights = np.array([0.7, -1.3, 2.0])

    def objective():
        return float(weights @ response_log_probs(model, rollout))

    log_probs, grads = weighted_log_prob_grads(model, rollout, weights)
    np.testing.assert_allclose(log_probs, response_log_probs(model, rollout))
    expected = numerical_gradients(model, objective)
    for name in grads:
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-5, atol=1e-8, err_msg=name)


def test_ascent_with_positive_weights_makes_the_response_more_likely():
    model = small_model()
    rollout = Rollout(np.array([1, 4, 2]), prompt_len=1)
    before = response_log_probs(model, rollout).sum()
    _, grads = weighted_log_prob_grads(model, rollout, np.ones(2))
    ascent_step(model, grads, lr=0.1)
    assert response_log_probs(model, rollout).sum() > before


def test_pad_masks_the_padding():
    values, mask = pad([np.array([1.0]), np.array([2.0, 3.0, 4.0])], value=-1.0)
    np.testing.assert_array_equal(values, [[1, -1, -1], [2, 3, 4]])
    np.testing.assert_array_equal(mask, [[1, 0, 0], [1, 1, 1]])
