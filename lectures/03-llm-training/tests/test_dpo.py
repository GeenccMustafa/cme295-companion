import copy

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from l03.dpo import (
    dpo_loss,
    dpo_loss_and_grads,
    dpo_step,
    implicit_reward,
    kl_regularized_reward,
    optimal_policy,
    sequence_log_prob,
)
from l03.metrics import token_log_probs
from l03.reward_model import PreferencePair, bradley_terry_probability
from l03.tiny_lm import TinyLM, Vocabulary, numerical_gradients

logp = np.log
PROMPT = [("user", "is the washing machine safe for my teddy bear ?")]
CHOSEN, REJECTED = "better not , wash it by hand .", "teddy bears are made of cotton ."
VOCAB = Vocabulary.build([PROMPT[0][1], CHOSEN, REJECTED])


def test_worked_example_from_the_lecture_notes():
    assert round(dpo_loss(logp(0.45), logp(0.10), logp(0.30), logp(0.20), beta=0.1), 4) == 0.6397
    assert round(dpo_loss(logp(0.45), logp(0.10), logp(0.30), logp(0.20), beta=1.0), 4) == 0.2877


def test_midterm_iii_10():
    # Reference: pi_ref(y_w) = 0.20, pi_ref(y_l) = 0.10, beta = 1.
    loss_a = dpo_loss(
        logp(0.20), logp(0.10), logp(0.20), logp(0.10), beta=1.0
    )  # model A = reference
    loss_b = dpo_loss(logp(0.10), logp(0.025), logp(0.20), logp(0.10), beta=1.0)
    assert np.isclose(loss_a, np.log(2))
    assert np.isclose(loss_b, -np.log(2 / 3))
    # B has the lower loss even though A gives the chosen response more probability:
    # DPO rewards the ratio to the reference, not the probability itself.
    assert loss_b < loss_a


@given(st.floats(-20, 0), st.floats(-20, 0), st.floats(0.01, 5))
def test_a_policy_equal_to_its_reference_has_loss_log_2(lw, ll, beta):
    assert np.isclose(dpo_loss(lw, ll, lw, ll, beta), np.log(2))


def test_kl_penalty_can_reverse_a_reward_ranking():
    scores = kl_regularized_reward(np.array([2.0, 2.6]), np.array([0.5, 4.0]), np.zeros(2), 0.2)
    np.testing.assert_allclose(scores, [1.9, 1.8])


@given(
    hnp.arrays(np.float64, 5, elements=st.floats(0.05, 1.0)),
    hnp.arrays(np.float64, 5, elements=st.floats(-3, 3)),
    st.floats(0.1, 5.0),
)
def test_the_implicit_reward_of_the_optimal_policy_recovers_the_preferences(ref, rewards, beta):
    ref = ref / ref.sum()
    pi_star = optimal_policy(ref, rewards, beta)
    r_hat = implicit_reward(np.log(pi_star), np.log(ref), beta)
    # r_hat = r - beta log Z: the same reward up to a constant ...
    np.testing.assert_allclose(r_hat - rewards, (r_hat - rewards)[0], atol=1e-9)
    # ... so it predicts exactly the same Bradley-Terry preferences.
    for i in range(5):
        for j in range(5):
            assert np.isclose(
                bradley_terry_probability(r_hat[i], r_hat[j]),
                bradley_terry_probability(rewards[i], rewards[j]),
            )


def test_beta_trades_reward_against_staying_close_to_the_reference():
    ref, rewards = np.array([0.7, 0.2, 0.1]), np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(optimal_policy(ref, rewards, beta=1e3), ref, atol=1e-3)
    assert optimal_policy(ref, rewards, beta=1e-2)[2] > 0.999


def test_sequence_log_prob_sums_the_response_tokens_only():
    pair = PreferencePair.from_chat(PROMPT, CHOSEN, REJECTED, VOCAB)
    model = TinyLM(len(VOCAB), seed=0)
    value = sequence_log_prob(model, pair.chosen, pair.chosen_mask)
    per_token = token_log_probs(model(pair.chosen[:-1]), pair.chosen[1:])
    assert np.isclose(value, per_token[pair.chosen_mask[1:] == 1].sum())


def test_dpo_gradients_match_finite_differences():
    vocab = Vocabulary.build(["a b c", "d e"])
    pairs = [
        PreferencePair.from_chat([("user", "a b")], "c d", "e e", vocab),
        PreferencePair.from_chat([("user", "b")], "d", "c a", vocab),
    ]
    reference = TinyLM(len(vocab), context_size=2, d_embed=3, d_hidden=4, seed=0)
    policy = TinyLM(len(vocab), context_size=2, d_embed=3, d_hidden=4, seed=1)
    _, grads = dpo_loss_and_grads(policy, reference, pairs, beta=0.5)
    expected = numerical_gradients(
        policy, lambda: dpo_loss_and_grads(policy, reference, pairs, 0.5)[0]
    )
    assert grads.keys() == expected.keys()
    for name in grads:
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-5, atol=1e-8, err_msg=name)


@pytest.mark.parametrize("beta", [0.1, 1.0])
def test_dpo_moves_probability_from_the_rejected_to_the_chosen_response(beta):
    pair = PreferencePair.from_chat(PROMPT, CHOSEN, REJECTED, VOCAB)
    reference = TinyLM(len(VOCAB), seed=0)
    policy = copy.deepcopy(reference)
    frozen = reference.hidden.W.copy()

    losses = [dpo_step(policy, reference, [pair], beta=beta, lr=0.5) for _ in range(60)]
    assert np.isclose(losses[0], np.log(2))
    assert losses[-1] < 0.5 * losses[0]

    def log_ratio(ids, mask):
        return sequence_log_prob(policy, ids, mask) - sequence_log_prob(reference, ids, mask)

    assert log_ratio(pair.chosen, pair.chosen_mask) > 0
    assert log_ratio(pair.rejected, pair.rejected_mask) < 0
    np.testing.assert_array_equal(reference.hidden.W, frozen)
