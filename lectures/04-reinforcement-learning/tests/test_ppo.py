import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from l04.ppo import (
    clipped_surrogate,
    clipped_surrogate_grad,
    gae,
    kl_estimate,
    kl_estimate_grad,
    kl_shaped_rewards,
    ppo_objective,
)

ratios = st.floats(0.05, 3.0)
advantages = st.floats(-5, 5).filter(lambda a: abs(a) > 1e-3)


def test_midterm_iv_9():
    rho, adv = np.array([1.4, 1.4]), np.array([2.0, -2.0])
    np.testing.assert_allclose(np.clip(rho, 0.8, 1.2), [1.2, 1.2])
    # A = +2: min(2.8, 2.4) selects the clipped term; A = -2: min(-2.8, -2.4) the unclipped one.
    np.testing.assert_allclose(clipped_surrogate(rho, adv), [2.4, -2.8])
    # Flat for A = +2 (no incentive to raise rho); slope A = -2 pulls rho back down.
    np.testing.assert_allclose(clipped_surrogate_grad(rho, adv), [0.0, -2.8])


@given(ratios, advantages, st.floats(0.05, 0.5))
def test_clipped_gradient_matches_finite_differences_in_log_space(rho, adv, eps):
    low, high = 1 - eps, 1 + eps
    if min(abs(rho - low), abs(rho - high)) < 1e-4:
        return  # the objective has a kink at the clip boundaries

    def j(log_rho):
        return clipped_surrogate(np.exp(log_rho), adv, eps)

    h = 1e-7
    numeric = (j(np.log(rho) + h) - j(np.log(rho) - h)) / (2 * h)
    assert np.isclose(clipped_surrogate_grad(np.array(rho), adv, eps), numeric, atol=1e-5)


@given(ratios, advantages)
def test_clipping_is_a_pessimistic_lower_bound(rho, adv):
    assert clipped_surrogate(np.array(rho), adv) <= rho * adv + 1e-12


@given(ratios, advantages)
def test_clipping_never_rewards_moving_further_in_the_favoured_direction(rho, adv):
    grad = clipped_surrogate_grad(np.array(rho), adv)
    if adv > 0 and rho > 1.2:
        assert grad == 0
    if adv < 0 and rho < 0.8:
        assert grad == 0


def test_inside_the_clip_range_ppo_is_the_importance_weighted_policy_gradient():
    rho, adv = np.array([0.9, 1.0, 1.15]), np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(clipped_surrogate(rho, adv), rho * adv)
    np.testing.assert_allclose(clipped_surrogate_grad(rho, adv), rho * adv)


def test_clip_higher_lets_positive_tokens_grow_further():
    rho, adv = np.array([1.25]), np.array([1.0])
    assert clipped_surrogate_grad(rho, adv, eps_low=0.2) == 0
    assert clipped_surrogate_grad(rho, adv, eps_low=0.2, eps_high=0.28) == 1.25


distributions = hnp.arrays(np.float64, 5, elements=st.floats(0.01, 1.0)).map(lambda p: p / p.sum())


@given(distributions, distributions)
def test_k1_and_k3_are_unbiased_and_k3_is_non_negative(p, q):
    exact = np.sum(p * np.log(p / q))
    logp, logq = np.log(p), np.log(q)
    assert np.isclose(p @ kl_estimate(logp, logq, "k1"), exact, atol=1e-10)
    assert np.isclose(p @ kl_estimate(logp, logq, "k3"), exact, atol=1e-10)
    assert np.all(kl_estimate(logp, logq, "k3") >= -1e-15)
    assert np.all(kl_estimate(logp, logq, "k2") >= 0)


def test_k1_can_be_negative_for_a_single_sample():
    assert kl_estimate(np.log([0.2]), np.log([0.5]), "k1")[0] < 0


@pytest.mark.parametrize("kind", ["k1", "k2", "k3"])
def test_kl_estimator_gradients_match_finite_differences(kind):
    logp, logq, h = np.log([0.3, 0.6]), np.log([0.5, 0.1]), 1e-6
    numeric = (kl_estimate(logp + h, logq, kind) - kl_estimate(logp - h, logq, kind)) / (2 * h)
    np.testing.assert_allclose(kl_estimate_grad(logp, logq, kind), numeric, atol=1e-6)


def test_unknown_kl_estimator_is_rejected():
    with pytest.raises(ValueError, match="k4"):
        kl_estimate(np.zeros(1), np.zeros(1), "k4")


def test_kl_shaped_rewards_sum_to_the_kl_regularized_reward():
    logp, logp_ref = np.log([0.5, 0.8, 0.9]), np.log([0.25, 0.4, 0.9])
    rewards = kl_shaped_rewards(2.0, logp, logp_ref, beta=0.1)
    assert np.isclose(rewards.sum(), 2.0 - 0.1 * (logp - logp_ref).sum())
    assert rewards[-1] == pytest.approx(2.0)


def test_lecture_example_advantage_of_box():
    advantages, returns = gae(np.array([0, 0, 0, 1.0]), np.array([0.5, 0.6, 0.7, 0.95]), lam=0)
    assert advantages[2] == pytest.approx(0.95 - 0.70)
    np.testing.assert_allclose(returns, [0.6, 0.7, 0.95, 1.0])


@given(hnp.arrays(np.float64, 6, elements=st.floats(-2, 2)), st.floats(-1, 1))
def test_gae_with_lambda_one_is_the_return_minus_the_value(values, reward):
    rewards = np.zeros(6)
    rewards[-1] = reward
    advantages, _ = gae(rewards, values, gamma=1.0, lam=1.0)
    np.testing.assert_allclose(advantages, reward - values, atol=1e-12)


def test_ppo_objective_ignores_padding_and_starts_at_the_mean_advantage():
    logp = np.log(np.array([[0.5, 0.2], [0.3, 0.9]]))
    adv, mask = np.array([[1.0, 1.0], [-2.0, 7.0]]), np.array([[1.0, 1.0], [1.0, 0.0]])
    objective, dlogp = ppo_objective(logp, logp, adv, mask)
    assert objective == pytest.approx(0.0)  # (1 + 1 - 2) / 3
    assert dlogp[1, 1] == 0
    np.testing.assert_allclose(dlogp[mask == 1], adv[mask == 1] / 3)
