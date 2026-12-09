import copy

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from l03.tiny_lm import TinyLM, numerical_gradients
from l04.grpo import group_advantages, grpo_objective, grpo_step, token_weights
from l04.rollout import Rollout, pad, response_log_probs, weighted_log_prob_grads


def test_midterm_iv_7_advantages_are_relative_to_each_prompts_own_group():
    first, second = group_advantages(np.array([8.0, 10.0])), group_advantages(np.array([2.0, 4.0]))
    assert first[0] < 0  # 8 is the worse answer of its group
    assert second[1] > 0  # 4 is the better answer of its group


def test_midterm_iv_10_outcome_rewards_give_every_token_the_same_advantage():
    rewards = np.array([1.0, 1.0, 0.0, 0.0])
    assert rewards.mean() == 0.5 and rewards.std() == 0.5
    advantages = group_advantages(rewards)
    np.testing.assert_allclose(advantages, [1, 1, -1, -1], atol=1e-5)
    # Response 2's false step gets the same +1 as response 1's valid steps.
    assert advantages[0] == advantages[1]


@given(st.floats(-5, 5), st.integers(2, 8))
def test_a_group_with_equal_rewards_gives_no_signal(reward, size):
    np.testing.assert_allclose(group_advantages(np.full(size, reward)), 0.0, atol=1e-9)


@given(hnp.arrays(np.float64, 6, elements=st.floats(0, 1)))
def test_group_advantages_are_centered(rewards):
    assert abs(group_advantages(rewards).sum()) < 1e-6
    assert abs(group_advantages(rewards, scale=False).sum()) < 1e-9


def test_dropping_the_std_removes_the_difficulty_bias():
    hard = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])  # solved once
    medium = np.array([1.0, 1, 1, 1, 0, 0, 0, 0])
    # With the std, the single success on a hard question gets a much larger advantage.
    assert group_advantages(hard)[0] > 2 * group_advantages(medium)[0]
    assert group_advantages(hard, scale=False)[0] == pytest.approx(0.875)
    assert group_advantages(medium, scale=False)[0] == pytest.approx(0.5)


@given(hnp.arrays(np.int64, 5, elements=st.integers(1, 50)))
def test_token_weights_of_grpo_and_dapo_sum_to_one(lengths):
    for loss_type in ("grpo", "dapo"):
        assert np.isclose(token_weights(lengths, loss_type) @ lengths, 1.0)


def test_grpo_dilutes_the_penalty_of_long_wrong_answers():
    lengths = np.array([2, 20])
    grpo, dapo = token_weights(lengths, "grpo"), token_weights(lengths, "dapo")
    dr_grpo = token_weights(lengths, "dr_grpo", max_len=32)
    assert grpo[1] == pytest.approx(grpo[0] / 10)  # each token of the long answer counts 10x less
    assert dapo[0] == dapo[1] and dr_grpo[0] == dr_grpo[1]
    # Each wrong answer (A = -1) costs GRPO 1/G in total, whatever its length.
    np.testing.assert_allclose(grpo * lengths, [0.5, 0.5])


def test_dr_grpo_needs_a_generation_budget():
    with pytest.raises(ValueError, match="max_len"):
        token_weights(np.array([3]), "dr_grpo")


def test_at_the_start_of_an_update_the_objective_is_the_mean_advantage():
    logp, mask = pad([np.log([0.5, 0.5]), np.log([0.2])])
    adv = np.array([1.0, -1.0])
    objective, dlogp = grpo_objective(logp, logp, logp, adv, mask, beta=0.04)
    assert objective == pytest.approx(0.0)  # ratio 1 and KL 0
    np.testing.assert_allclose(dlogp, [[0.25, 0.25], [-0.5, 0.0]])


def make_group():
    old = TinyLM(6, context_size=2, d_embed=3, d_hidden=4, seed=0)
    ref = TinyLM(6, context_size=2, d_embed=3, d_hidden=4, seed=2)
    policy = TinyLM(6, context_size=2, d_embed=3, d_hidden=4, seed=1)
    rollouts = [Rollout(np.array(ids), 2) for ids in ([1, 4, 2, 5], [1, 4, 3], [1, 4, 5, 5, 2])]
    logp_old = pad([response_log_probs(old, r) for r in rollouts])[0]
    logp_ref = pad([response_log_probs(ref, r) for r in rollouts])[0]
    return policy, rollouts, logp_old, logp_ref, np.array([1.2, -0.3, -0.9])


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
def test_grpo_gradients_match_finite_differences_through_the_model(loss_type):
    policy, rollouts, logp_old, logp_ref, adv = make_group()
    kwargs = dict(beta=0.1, eps_low=0.2, eps_high=0.28, loss_type=loss_type, max_len=4)

    def objective():
        logp, mask = pad([response_log_probs(policy, r) for r in rollouts])
        return grpo_objective(logp, logp_old, logp_ref, adv, mask, **kwargs)

    _, dlogp = objective()
    grads = {k: np.zeros_like(v) for k, v in policy.trainable_parameters().items()}
    for i, r in enumerate(rollouts):
        for k, g in weighted_log_prob_grads(policy, r, dlogp[i, : r.response.size])[1].items():
            grads[k] += g
    expected = numerical_gradients(policy, lambda: objective()[0])
    for name in grads:
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-4, atol=1e-8, err_msg=name)


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
def test_grpo_learns_a_verifiable_task_and_leaves_the_reference_alone(loss_type):
    reference = TinyLM(8, context_size=2, d_embed=4, d_hidden=8, seed=0)
    policy = copy.deepcopy(reference)
    frozen = reference.hidden.W.copy()
    tasks = [([1, 6], lambda resp: float(resp[0] == 3)), ([1, 7], lambda resp: float(resp[0] == 5))]
    rng = np.random.default_rng(0)
    kwargs = dict(lr=2.0, max_new_tokens=2, num_updates=2, loss_type=loss_type)
    rewards = [grpo_step(policy, reference, tasks, rng, **kwargs).mean_reward for _ in range(60)]
    assert np.mean(rewards[-10:]) > 0.8
    assert np.mean(rewards[-10:]) > np.mean(rewards[:5]) + 0.4
    np.testing.assert_array_equal(reference.hidden.W, frozen)
