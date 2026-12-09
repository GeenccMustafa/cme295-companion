import copy

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from l03.metrics import log_softmax
from l03.tiny_lm import TinyLM, numerical_gradients
from l04.distillation import (
    fit_gaussian,
    kl_divergence,
    on_policy_distillation_loss_and_grads,
    on_policy_distillation_step,
    reverse_kl_grad,
    sampled_reverse_kl,
)
from l04.rollout import Rollout, response_log_probs, sample_rollouts

logits = hnp.arrays(np.float64, 5, elements=st.floats(-4, 4))


@given(logits, logits)
def test_kl_is_non_negative_and_zero_on_equal_inputs(a, b):
    p, q = log_softmax(a), log_softmax(b)
    assert kl_divergence(p, q) >= -1e-12
    assert np.isclose(kl_divergence(p, p), 0.0, atol=1e-12)


def test_kl_is_not_symmetric():
    p, q = np.log([0.9, 0.1]), np.log([0.5, 0.5])
    assert not np.isclose(kl_divergence(p, q), kl_divergence(q, p))


def test_zero_probability_terms_contribute_nothing():
    p = np.array([0.0, np.log(0.5), np.log(0.5)])
    p[0] = -np.inf
    assert np.isclose(kl_divergence(p, np.log([0.2, 0.4, 0.4])), np.log(1.25))


@given(logits, logits)
def test_reverse_kl_gradient_matches_finite_differences(student, teacher):
    t = log_softmax(teacher)
    h = 1e-6
    numeric = [
        (
            kl_divergence(log_softmax(student + h * e), t)
            - kl_divergence(log_softmax(student - h * e), t)
        )
        / (2 * h)
        for e in np.eye(5)
    ]
    np.testing.assert_allclose(reverse_kl_grad(student, t), numeric, atol=1e-6)


def test_midterm_iv_6_reverse_kl_punishes_mass_where_the_teacher_has_none():
    teacher = np.log([0.5, 0.5 - 1e-6, 1e-6])
    misses_a_mode = np.log([0.98, 0.01, 0.01])  # D: ignores teacher mode 1
    mass_on_impossible = np.log([0.45, 0.45, 0.10])  # A: 10% where the teacher has ~0
    assert kl_divergence(mass_on_impossible, teacher) > kl_divergence(misses_a_mode, teacher)
    # Forward KL ranks them the other way: it is the missed mode that costs.
    assert kl_divergence(teacher, misses_a_mode) > kl_divergence(teacher, mass_on_impossible)


def test_reverse_kl_is_mode_seeking_and_forward_kl_is_mode_covering():
    support = np.arange(11.0)
    teacher = np.log(np.exp(-((support - 2) ** 2)) + np.exp(-((support - 8) ** 2)))
    teacher -= np.log(np.exp(teacher).sum())
    grid = np.linspace(0, 10, 101), np.linspace(0.3, 5, 48)
    mu_f, sigma_f = fit_gaussian(teacher, support, "forward", *grid)
    mu_r, sigma_r = fit_gaussian(teacher, support, "reverse", *grid)
    assert mu_f == pytest.approx(5.0) and sigma_f > 2.5
    assert mu_r in (pytest.approx(2.0), pytest.approx(8.0)) and sigma_r < 1.5


def test_sampled_reverse_kl_is_unbiased():
    s, t = np.log([0.6, 0.3, 0.1]), np.log([0.2, 0.5, 0.3])
    tokens = np.arange(3)
    assert np.isclose(np.exp(s) @ sampled_reverse_kl(s[tokens], t[tokens]), kl_divergence(s, t))


def tiny(seed, hidden=4, context=2):
    return TinyLM(6, context_size=context, d_embed=3, d_hidden=hidden, seed=seed)


def test_a_student_identical_to_its_teacher_has_zero_loss():
    model = tiny(0)
    rollouts = sample_rollouts(model, [1, 2], 3, np.random.default_rng(0), 3)
    loss, grads = on_policy_distillation_loss_and_grads(model, copy.deepcopy(model), rollouts)
    assert loss == pytest.approx(0.0, abs=1e-12)
    assert all(np.allclose(g, 0) for g in grads.values())


def test_distillation_gradients_match_finite_differences():
    student, teacher = tiny(0), tiny(1, hidden=7, context=3)
    rollouts = [Rollout(np.array([1, 2, 4, 5]), 2), Rollout(np.array([3, 1, 2]), 1)]
    hints = [[1, 3, 3, 2], [3]]  # the teacher reads a different prompt
    _, grads = on_policy_distillation_loss_and_grads(student, teacher, rollouts, hints)
    expected = numerical_gradients(
        student, lambda: on_policy_distillation_loss_and_grads(student, teacher, rollouts, hints)[0]
    )
    for name in grads:
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-5, atol=1e-8, err_msg=name)


def test_the_teacher_sees_its_own_prompt_but_grades_the_same_response():
    student, teacher = tiny(0), tiny(1)
    rollout = Rollout(np.array([1, 2, 4, 5]), 2)
    plain, _ = on_policy_distillation_loss_and_grads(student, teacher, [rollout])
    hinted, _ = on_policy_distillation_loss_and_grads(student, teacher, [rollout], [[3, 3, 1, 3]])
    assert plain != pytest.approx(hinted)


def test_on_policy_distillation_pulls_the_student_toward_the_teacher():
    teacher, student = tiny(1, hidden=8), tiny(0)
    frozen = teacher.output.W.copy()
    rng = np.random.default_rng(0)
    prompts = [[1, 2], [3, 4]]
    losses = [
        on_policy_distillation_step(student, teacher, prompts, rng, lr=1.0, max_new_tokens=3)
        for _ in range(80)
    ]
    assert np.mean(losses[-10:]) < 0.3 * np.mean(losses[:5])
    np.testing.assert_array_equal(teacher.output.W, frozen)
    # The student now scores its samples almost like the teacher does.
    rollout = sample_rollouts(student, [1, 2], 1, rng, 3)[0]
    np.testing.assert_allclose(
        response_log_probs(student, rollout), response_log_probs(teacher, rollout), atol=0.5
    )
