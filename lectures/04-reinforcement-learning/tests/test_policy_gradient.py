import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from l04.policy_gradient import (
    estimator_variance,
    exact_policy_gradient,
    expected_reward,
    importance_sampled_objective,
    reinforce,
    reinforce_estimate,
    score_function,
    softmax_policy,
)

vectors = hnp.arrays(np.float64, 4, elements=st.floats(-3, 3))


@given(vectors, vectors)
def test_exact_gradient_matches_finite_differences_of_the_expected_reward(logits, rewards):
    eps = 1e-6
    numeric = np.array(
        [
            (
                expected_reward(logits + eps * e, rewards)
                - expected_reward(logits - eps * e, rewards)
            )
            / (2 * eps)
            for e in np.eye(4)
        ]
    )
    np.testing.assert_allclose(exact_policy_gradient(logits, rewards), numeric, atol=1e-6)


@given(vectors)
def test_the_score_function_has_zero_mean(logits):
    pi = softmax_policy(logits)
    np.testing.assert_allclose(pi @ score_function(logits, np.arange(4)), 0.0, atol=1e-12)


@given(vectors, vectors, st.floats(-10, 10))
def test_a_baseline_does_not_change_the_expected_gradient(logits, rewards, baseline):
    pi = softmax_policy(logits)
    per_action = (rewards - baseline)[:, None] * score_function(logits, np.arange(4))
    np.testing.assert_allclose(pi @ per_action, exact_policy_gradient(logits, rewards), atol=1e-9)


def test_reinforce_is_unbiased():
    rng = np.random.default_rng(0)
    logits, rewards = np.array([0.5, -0.2, 0.0]), np.array([1.0, 3.0, -1.0])
    actions = rng.choice(3, size=200_000, p=softmax_policy(logits))
    estimate = reinforce_estimate(logits, actions, rewards[actions])
    np.testing.assert_allclose(estimate, exact_policy_gradient(logits, rewards), atol=0.02)


def test_lecture_toy_example_a_baseline_removes_the_variance():
    logits, rewards = np.zeros(2), np.array([101.0, 100.0])
    np.testing.assert_allclose(exact_policy_gradient(logits, rewards), [0.25, -0.25])
    np.testing.assert_allclose(estimator_variance(logits, rewards, 0.0), [2525.0625] * 2)
    np.testing.assert_allclose(estimator_variance(logits, rewards, 100.5), [0.0, 0.0], atol=1e-12)


@given(vectors, vectors)
def test_the_mean_reward_is_a_better_baseline_than_zero_when_rewards_are_offset(logits, rewards):
    offset = rewards + 100.0
    mean = softmax_policy(logits) @ offset
    assert (
        estimator_variance(logits, offset, mean).sum()
        <= estimator_variance(logits, offset, 0.0).sum() + 1e-9
    )


@given(vectors, vectors, vectors)
def test_importance_weighting_recovers_the_new_objective_exactly(old, new, rewards):
    # Weighting each action by pi_old instead of sampling it turns the estimate into a sum.
    pi_old = softmax_policy(old)
    logp_old, logp_new = np.log(pi_old), np.log(softmax_policy(new))
    estimate = importance_sampled_objective(pi_old * rewards * 4, logp_new, logp_old)
    assert np.isclose(estimate, expected_reward(new, rewards))


def test_reinforce_learns_the_best_action():
    rewards = np.array([0.0, 0.2, 1.0, 0.1])
    theta, history = reinforce(np.zeros(4), rewards, 200, 1.0, 16, np.random.default_rng(0))
    assert history[0] < 0.4
    assert expected_reward(theta, rewards) > 0.95
    assert np.argmax(theta) == 2


def test_without_a_baseline_offset_rewards_make_learning_unstable():
    rewards = np.array([100.0, 100.2, 101.0, 100.1])
    finals = []
    for use_baseline in (True, False):
        returns = [
            expected_reward(
                reinforce(
                    np.zeros(4), rewards, 50, 0.05, 4, np.random.default_rng(s), use_baseline
                )[0],
                rewards,
            )
            for s in range(20)
        ]
        finals.append(np.std(returns))
    with_baseline, without = finals
    assert with_baseline < without
