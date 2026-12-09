r"""Low-rank adaptation (LoRA): finetuning a small fraction of the weights.

Full finetuning updates every weight, so it needs as much memory for
gradients and optimizer state as pretraining did, and every finetuned task
produces a full copy of the model. LoRA [1]_ freezes the pretrained weight
matrix :math:`W_0` and learns a low-rank correction instead:

.. math::

    h = W_0 x + \frac{\alpha}{r}\, B A x, \qquad
    B \in \mathbb{R}^{d_{out} \times r},\;
    A \in \mathbb{R}^{r \times d_{in}},\; r \ll \min(d_{in}, d_{out}).

Only :math:`A` and :math:`B` are trained: :math:`r (d_{in} + d_{out})`
numbers instead of :math:`d_{in} d_{out}`. The bet is that the change a
finetune needs is "low-rank": it moves the weights along a few directions
only. In practice LoRA comes close to full finetuning at a small fraction
of the cost, and because the adapter is tiny, switching tasks means
switching adapters on the same frozen model.

Notes
-----
:math:`A` starts random (Gaussian) and :math:`B` starts at zero, so
:math:`BA = 0` and the adapted model is exactly the pretrained model at the
first step. The update is scaled by :math:`\alpha / r` so that changing
the rank does not require retuning the learning rate; the paper sets
:math:`\alpha` to the first rank it tries and leaves it there.

After training the correction can be merged,
:math:`W = W_0 + \frac{\alpha}{r} BA`, so inference costs nothing extra.

*Where to put adapters.* The paper adapts the attention projections, mostly
:math:`W_q` and :math:`W_v`. The lecture's updated guidance follows
Thinking Machines' "LoRA Without Regret" (2025): apply LoRA to every
linear layer, the MLP in particular, since that is where most weights are.

*Shapes.* :math:`A` and :math:`B` have the shapes of the paper, which
writes :math:`h = W_0 x` for column vectors. The layers of this repository
compute ``x @ W`` with ``W`` of shape ``(d_in, d_out)``, so the correction
enters as :math:`(BA)^\top`.

References
----------
.. [1] E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language
   Models", 2021, Section 4.1. https://arxiv.org/abs/2106.09685

Examples
--------
A frozen 512 → 1024 projection with rank 2 trains 3,072 weights instead of
524,288:

>>> rng = np.random.default_rng(0)
>>> layer = LoRALinear(Linear(512, 1024, rng), rank=2, rng=rng)
>>> layer.A.shape, layer.B.shape, layer.num_trainable_parameters()
((2, 512), (1024, 2), 3072)
"""

from __future__ import annotations

import copy

import numpy as np

from .tiny_lm import Grads, Linear, TinyLM

__all__ = ["LoRALinear", "add_lora", "merge_lora"]


class LoRALinear:
    """A frozen :class:`~l03.tiny_lm.Linear` layer plus a trainable low-rank update.

    Parameters
    ----------
    base : Linear
        The pretrained layer; its weights are never updated.
    rank : int
        Rank ``r`` of the update.
    rng : numpy.random.Generator
        Source of randomness for ``A``.
    alpha : float, optional
        Scale numerator ``alpha``; defaults to `rank`, so the scale is 1.

    Attributes
    ----------
    A : numpy.ndarray of shape (rank, d_in)
        Down-projection, initialized from N(0, 1/d_in).
    B : numpy.ndarray of shape (d_out, rank)
        Up-projection, initialized to zero.
    scale : float
        ``alpha / rank``.
    """

    def __init__(
        self, base: Linear, rank: int, rng: np.random.Generator, alpha: float | None = None
    ):
        d_in, d_out = base.W.shape
        self.base = base
        self.rank = rank
        self.scale = (rank if alpha is None else alpha) / rank
        self.A = rng.normal(0.0, 1.0 / np.sqrt(d_in), (rank, d_in))
        self.B = np.zeros((d_out, rank))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the frozen layer and the low-rank update to ``x`` of shape (..., d_in)."""
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    def parameters(self) -> Grads:
        """Return the trainable arrays ``A`` and ``B``."""
        return {"A": self.A, "B": self.B}

    def num_trainable_parameters(self) -> int:
        """Return ``rank * (d_in + d_out)``."""
        return self.A.size + self.B.size

    def delta_weight(self) -> np.ndarray:
        """Return the update ``scale * (B A)^T`` in the ``(d_in, d_out)`` layout of ``W``."""
        return self.scale * (self.B @ self.A).T

    def merged(self) -> Linear:
        """Return a plain layer with the update folded into its weights."""
        return Linear.from_weights(self.base.W + self.delta_weight(), self.base.b)

    def backward(self, x: np.ndarray, grad_out: np.ndarray) -> tuple[np.ndarray, Grads]:
        """Propagate gradients; only ``A`` and ``B`` receive weight gradients.

        Parameters
        ----------
        x : numpy.ndarray of shape (..., d_in)
            Input of the forward pass.
        grad_out : numpy.ndarray of shape (..., d_out)
            Gradient of the loss with respect to the output.

        Returns
        -------
        grad_x : numpy.ndarray of shape (..., d_in)
            Gradient with respect to the input, through both paths.
        grads : dict of str to numpy.ndarray
            Gradients with respect to ``A`` and ``B``.
        """
        x2, g2 = x.reshape(-1, x.shape[-1]), grad_out.reshape(-1, grad_out.shape[-1])
        u = x2 @ self.A.T  # (N, r): input projected onto the r directions of A
        du = self.scale * g2 @ self.B  # (N, r)
        grads = {"A": du.T @ x2, "B": self.scale * g2.T @ u}
        grad_x = grad_out @ self.base.W.T + self.scale * (grad_out @ self.B) @ self.A
        return grad_x, grads


def add_lora(
    model: TinyLM,
    rank: int,
    alpha: float | None = None,
    layers: tuple[str, ...] = ("hidden", "output"),
    seed: int = 0,
) -> TinyLM:
    """Return a copy of a model whose chosen layers carry LoRA adapters.

    The copy's embeddings and base weights are frozen, so training it
    updates only the adapters, and the original model is left untouched.

    Parameters
    ----------
    model : TinyLM
        Pretrained (or finetuned) model.
    rank : int
        Rank of every adapter.
    alpha : float, optional
        Scale numerator; defaults to `rank`.
    layers : tuple of str, default ("hidden", "output")
        Attribute names of the linear layers to adapt; the default adapts
        all of them, as current guidance recommends.
    seed : int, default 0
        Seed for the ``A`` matrices.

    Returns
    -------
    TinyLM
        The adapted copy.
    """
    rng = np.random.default_rng(seed)
    adapted = copy.deepcopy(model)
    adapted.train_embedding = False
    for name in layers:
        setattr(adapted, name, LoRALinear(getattr(adapted, name), rank, rng, alpha))
    return adapted


def merge_lora(model: TinyLM) -> TinyLM:
    """Return a copy of a model with every adapter merged into its layer.

    Parameters
    ----------
    model : TinyLM
        A model returned by :func:`add_lora`, usually after training.

    Returns
    -------
    TinyLM
        A model with plain :class:`~l03.tiny_lm.Linear` layers and the same
        outputs.
    """
    merged = copy.deepcopy(model)
    for name in ("hidden", "output"):
        layer = getattr(merged, name)
        if isinstance(layer, LoRALinear):
            setattr(merged, name, layer.merged())
    return merged
