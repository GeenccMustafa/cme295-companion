import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from l02.rope import apply_rope, rope_frequencies
from l03.long_context import (
    apply_rotary,
    interpolate_positions,
    ntk_aware_base,
    yarn_attention_factor,
    yarn_frequencies,
)

rng = np.random.default_rng(0)
HEAD_DIM, CONTEXT, SCALE = 64, 4096, 4.0


def test_apply_rotary_with_default_frequencies_is_lecture_02_rope():
    x, positions = rng.normal(size=(3, 7, 16)), np.arange(7)
    np.testing.assert_allclose(
        apply_rotary(x, positions, rope_frequencies(16)), apply_rope(x, positions)
    )


@given(st.integers(0, 10_000), st.integers(0, 10_000), st.integers(-5_000, 5_000))
def test_scores_depend_only_on_relative_position_for_any_frequencies(m, n, shift):
    freqs = yarn_frequencies(HEAD_DIM, SCALE, CONTEXT)
    q, k = np.random.default_rng(1).normal(size=(2, 1, HEAD_DIM))

    def score(a, b):
        qa = apply_rotary(q, np.array([a], dtype=float), freqs)
        kb = apply_rotary(k, np.array([b], dtype=float), freqs)
        return (qa @ kb.T).item()

    assert np.isclose(score(m, n), score(m + shift, n + shift))


def test_position_interpolation_maps_the_long_window_into_the_trained_one():
    positions = interpolate_positions(np.arange(4 * CONTEXT), SCALE)
    assert positions.max() < CONTEXT
    assert positions[10_000] == 2_500


def test_ntk_aware_base_for_head_dim_128_and_scale_4():
    assert round(ntk_aware_base(10_000.0, 4.0, 128)) == 40_890


def test_ntk_aware_keeps_the_fastest_pair_and_slows_the_slowest_by_the_scale():
    old = rope_frequencies(HEAD_DIM)
    new = rope_frequencies(HEAD_DIM, ntk_aware_base(10_000.0, SCALE, HEAD_DIM))
    assert new[0] == old[0] == 1.0
    assert np.isclose(new[-1], old[-1] / SCALE)
    assert np.all((new <= old + 1e-15) & (new >= old / SCALE - 1e-15))


def test_yarn_leaves_fast_pairs_alone_and_interpolates_slow_pairs():
    old = rope_frequencies(HEAD_DIM)
    new = yarn_frequencies(HEAD_DIM, SCALE, CONTEXT)
    rotations = CONTEXT * old / (2 * np.pi)  # r(d): full turns within the trained context
    np.testing.assert_allclose(new[rotations > 32], old[rotations > 32])
    np.testing.assert_allclose(new[rotations < 1], old[rotations < 1] / SCALE)
    ratio = new / old
    assert np.all(np.diff(ratio) <= 1e-12)  # from 1 (fast pairs) down to 1/s (slow pairs)


def test_scale_one_changes_nothing():
    np.testing.assert_allclose(yarn_frequencies(HEAD_DIM, 1.0, CONTEXT), rope_frequencies(HEAD_DIM))
    assert ntk_aware_base(10_000.0, 1.0, HEAD_DIM) == 10_000.0
    assert yarn_attention_factor(1.0) == 1.0


@pytest.mark.parametrize(
    "method",
    [
        lambda: (rope_frequencies(HEAD_DIM), lambda p: interpolate_positions(p, SCALE)),
        lambda: (rope_frequencies(HEAD_DIM, ntk_aware_base(10_000.0, SCALE, HEAD_DIM)), None),
        lambda: (yarn_frequencies(HEAD_DIM, SCALE, CONTEXT), None),
    ],
    ids=["position-interpolation", "ntk-aware", "yarn"],
)
def test_the_slowest_pair_never_leaves_the_trained_angle_range(method):
    freqs, transform = method()
    positions = np.arange(SCALE * CONTEXT)
    if transform is not None:
        positions = transform(positions)
    trained_limit = CONTEXT * rope_frequencies(HEAD_DIM)[-1]  # positions in [0, L)
    assert positions.max() * freqs[-1] < trained_limit


def test_without_scaling_the_slowest_pair_extrapolates():
    positions = np.arange(SCALE * CONTEXT)
    slowest = rope_frequencies(HEAD_DIM)[-1]
    assert positions.max() * slowest > CONTEXT * slowest


def test_yarn_attention_factor_matches_the_paper():
    assert np.isclose(yarn_attention_factor(4.0), 0.1 * np.log(4.0) + 1)
    assert round(yarn_attention_factor(40.0), 4) == 1.3689
