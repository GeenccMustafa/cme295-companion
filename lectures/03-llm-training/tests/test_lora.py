import numpy as np
import pytest

from l03.lora import LoRALinear, add_lora, merge_lora
from l03.tiny_lm import Linear, TinyLM, fit, language_model_loss, numerical_gradients

rng = np.random.default_rng(0)


def trained_adapter(base, rank=2):
    """An adapter whose B is no longer zero, as after some training."""
    layer = LoRALinear(base, rank, np.random.default_rng(1), alpha=4.0)
    layer.B[:] = np.random.default_rng(2).normal(size=layer.B.shape)
    return layer


@pytest.mark.parametrize(("rank", "expected"), [(2, 3_072), (16, 24_576)])
def test_midterm_parameter_count(rank, expected):
    # Midterm III.9: a frozen 1024 x 512 matrix (512 inputs, 1024 outputs).
    layer = LoRALinear(Linear(512, 1024, rng), rank, rng)
    assert layer.A.shape == (rank, 512)
    assert layer.B.shape == (1024, rank)
    assert layer.num_trainable_parameters() == expected


def test_qwen3_q_proj_with_rank_16_trains_under_one_percent():
    layer = LoRALinear(Linear(4096, 4096, rng), 16, rng)
    assert layer.num_trainable_parameters() == 131_072
    assert round(100 * layer.num_trainable_parameters() / 4096**2, 2) == 0.78


def test_a_fresh_adapter_does_not_change_the_layer():
    base = Linear(6, 4, rng)
    x = rng.normal(size=(3, 6))
    np.testing.assert_array_equal(LoRALinear(base, 2, rng)(x), base(x))


def test_the_update_has_at_most_the_adapter_rank():
    layer = trained_adapter(Linear(8, 6, rng), rank=2)
    assert np.linalg.matrix_rank(layer.delta_weight()) == 2


def test_alpha_scales_the_update():
    layer = trained_adapter(Linear(8, 6, rng), rank=2)
    np.testing.assert_allclose(layer.delta_weight(), 2.0 * (layer.B @ layer.A).T)


def test_merged_layer_gives_the_same_outputs():
    layer = trained_adapter(Linear(8, 6, rng))
    x = rng.normal(size=(5, 8))
    np.testing.assert_allclose(layer.merged()(x), layer(x))


def test_adapted_model_trains_only_the_adapters():
    base = TinyLM(vocab_size=9, context_size=2, d_embed=3, d_hidden=5)
    adapted = add_lora(base, rank=2)
    assert set(adapted.trainable_parameters()) == {"hidden.A", "hidden.B", "output.A", "output.B"}
    assert adapted.num_trainable_parameters() == 2 * (6 + 5) + 2 * (5 + 9)
    assert base.train_embedding  # the original model is untouched


def test_lora_gradients_match_finite_differences():
    model = add_lora(TinyLM(vocab_size=7, context_size=2, d_embed=3, d_hidden=5), rank=2)
    for name in ("hidden", "output"):
        getattr(model, name).B[:] = np.random.default_rng(3).normal(
            size=getattr(model, name).B.shape
        )
    ids = np.array([[1, 4, 2, 6, 3], [2, 2, 0, 1, 6]])
    _, grads = language_model_loss(model, ids)
    expected = numerical_gradients(model, lambda: language_model_loss(model, ids)[0])
    assert grads.keys() == expected.keys()
    for name in grads:
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-5, atol=1e-8, err_msg=name)


def test_finetuning_with_lora_lowers_the_loss_and_leaves_the_base_weights_alone():
    data_rng = np.random.default_rng(0)
    pretrain = data_rng.integers(0, 12, size=60)
    task = np.tile([3, 1, 4, 1, 5, 9, 2, 6], 6)
    base = TinyLM(vocab_size=12, context_size=3, seed=0)
    fit(base, pretrain, steps=50, lr=0.5)
    frozen = {k: v.copy() for k, v in base.trainable_parameters().items()}

    adapted = add_lora(base, rank=4)
    losses = fit(adapted, task, steps=200, lr=0.5)
    assert losses[-1] < 0.2 * losses[0]
    for name, value in frozen.items():
        np.testing.assert_array_equal(base.trainable_parameters()[name], value)
    np.testing.assert_array_equal(adapted.embedding, base.embedding)

    merged = merge_lora(adapted)
    np.testing.assert_allclose(merged(task), adapted(task))
    assert isinstance(merged.hidden, Linear) and isinstance(merged.output, Linear)
