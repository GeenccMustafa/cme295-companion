from math import comb

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from l03.reward_model import (
    PreferencePair,
    RewardModel,
    bradley_terry_loss,
    bradley_terry_probability,
    ranking_to_pairs,
    sigmoid,
)
from l03.sft import render_chat
from l03.tiny_lm import TinyLM, Vocabulary, fit

PROMPT = [("user", "suggest an activity with my teddy bear")]
PAIRS = [
    ("watch a movie together .", "do not spend time with your teddy bear ."),
    ("read poetry together .", "ignore it ."),
    ("have a picnic outside .", "throw it away ."),
]
VOCAB = Vocabulary.build([PROMPT[0][1], *(text for pair in PAIRS for text in pair)])

finite = st.floats(-50, 50)


def test_worked_example_from_the_lecture_notes():
    assert round(bradley_terry_probability(2.0, 0.5), 4) == 0.8176
    assert round(bradley_terry_loss(np.array([2.0]), np.array([0.5])), 4) == 0.2014
    assert round(bradley_terry_loss(np.array([0.5]), np.array([2.0])), 4) == 1.7014


def test_equal_rewards_give_a_coin_flip_and_a_loss_of_log_2():
    assert bradley_terry_probability(1.3, 1.3) == 0.5
    assert np.isclose(bradley_terry_loss(np.zeros(3), np.zeros(3)), np.log(2))


@given(finite, finite, finite)
def test_adding_a_constant_to_both_rewards_changes_nothing(r_i, r_j, c):
    # Midterm III.4: rewards 12 and 10.5 say the same as 2 and 0.5.
    assert np.isclose(
        bradley_terry_probability(r_i + c, r_j + c), bradley_terry_probability(r_i, r_j)
    )


@given(finite, finite)
def test_the_two_preference_probabilities_sum_to_one(r_i, r_j):
    assert np.isclose(bradley_terry_probability(r_i, r_j) + bradley_terry_probability(r_j, r_i), 1)


def test_extreme_margins_stay_finite():
    with np.errstate(over="raise", invalid="raise"):
        assert bradley_terry_loss(np.array([1e4]), np.array([-1e4])) == 0.0
        assert bradley_terry_loss(np.array([-1e4]), np.array([1e4])) == 2e4
        assert sigmoid(-1e4) == 0.0


def test_wrongly_ranked_pairs_get_the_larger_gradient():
    def slope(margin, eps=1e-6):
        return (
            bradley_terry_loss(np.array([margin + eps]), np.zeros(1))
            - bradley_terry_loss(np.array([margin - eps]), np.zeros(1))
        ) / (2 * eps)

    assert np.isclose(slope(-1.5), -sigmoid(1.5))  # wrong way round: about -0.82
    assert np.isclose(slope(1.5), -sigmoid(-1.5))  # right way round: about -0.18
    assert abs(slope(-1.5)) > 4 * abs(slope(1.5))


def test_a_ranking_of_k_responses_gives_k_choose_2_pairs():
    assert ranking_to_pairs(["B", "A", "D"]) == [("B", "A"), ("B", "D"), ("A", "D")]
    for k in (4, 9):  # InstructGPT's range
        assert len(ranking_to_pairs(list(range(k)))) == comb(k, 2)


def test_preference_pairs_share_the_prompt_and_mask_only_the_responses():
    pair = PreferencePair.from_chat(PROMPT, *PAIRS[0], VOCAB)
    prompt_ids, _ = render_chat(PROMPT, VOCAB)
    n = len(prompt_ids) + 1  # the prompt and the [assistant] tag
    np.testing.assert_array_equal(pair.chosen[:n], pair.rejected[:n])
    assert pair.chosen_mask[:n].sum() == pair.rejected_mask[:n].sum() == 0
    assert VOCAB.decode(pair.chosen[pair.chosen_mask == 1]) == PAIRS[0][0] + " [EOS]"


def test_training_the_head_ranks_every_chosen_response_higher():
    backbone = TinyLM(len(VOCAB), seed=0)
    texts = [render_chat([*PROMPT, ("assistant", t)], VOCAB)[0] for pair in PAIRS for t in pair]
    for ids in texts:
        fit(backbone, np.array(ids), steps=20, lr=0.5)
    frozen = backbone.hidden.W.copy()

    reward_model = RewardModel(backbone)
    pairs = [PreferencePair.from_chat(PROMPT, good, bad, VOCAB) for good, bad in PAIRS]
    losses = reward_model.fit(pairs, steps=300, lr=1.0)
    assert np.isclose(losses[0], np.log(2))
    assert losses[-1] < 0.1
    for p in pairs:
        assert reward_model(p.chosen) > reward_model(p.rejected)
    np.testing.assert_array_equal(backbone.hidden.W, frozen)
