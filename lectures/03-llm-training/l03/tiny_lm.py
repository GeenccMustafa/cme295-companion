r"""A tiny language model that can actually be trained, with hand-written gradients.

Lectures 01 and 02 build Transformers with random weights, which is enough
to follow shapes but not to see training happen. Training needs gradients,
and deriving them by hand for attention is long. This module therefore
uses the simplest neural language model that still has everything the
training stages of this lecture need: the neural probabilistic language
model of Bengio et al. (2003) [1]_. Each position looks at a fixed window
of the previous ``c`` tokens, concatenates their embeddings, applies one
hidden layer and scores the next token:

.. math::

    x_t &= [E_{w_t}; E_{w_{t-1}}; \dots; E_{w_{t-c+1}}]
           \in \mathbb{R}^{c\,d_e} \\
    h_t &= \tanh(x_t W_1 + b_1) \in \mathbb{R}^{d_h} \\
    \text{logits}_t &= h_t W_2 + b_2 \in \mathbb{R}^{V}.

Row :math:`t` of the logits scores the token at position :math:`t + 1`,
exactly as in the Transformer of Lecture 02, and the model is trained with
the same next-token cross-entropy. The pretraining, finetuning, LoRA,
reward-model and DPO code of this lecture only relies on that interface
(logits per position and their gradient), so the same code would work with
a Transformer and an automatic-differentiation library.

Notes
-----
For the mean cross-entropy over :math:`N` target tokens, the gradient with
respect to the logits is

.. math::

    \frac{\partial \mathcal{L}}{\partial\, \text{logits}_t}
    = \frac{1}{N}\bigl(\operatorname{softmax}(\text{logits}_t)
                       - \mathbf{1}_{x_{t+1}}\bigr),

and the chain rule carries it back through the output layer, the
:math:`\tanh` (derivative :math:`1 - h^2`), the hidden layer and finally
into the embedding rows that were looked up. With per-position weights
:math:`m_t` (a loss mask), :math:`1/N` becomes :math:`m_t / \sum_s m_s`.
The tests check every gradient against finite differences.

Training uses plain gradient descent on the full batch, which is enough
for the toy corpora here. Real runs use mini-batches and Adam-style
optimizers (Lecture 05).

References
----------
.. [1] Y. Bengio, R. Ducharme, P. Vincent and C. Jauvin, "A Neural
   Probabilistic Language Model", Journal of Machine Learning Research 3,
   2003. https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf

Examples
--------
>>> vocab = Vocabulary.build(["the bear reads . the bear sleeps ."])
>>> ids = np.array(vocab.encode("the bear reads . the bear sleeps ."))
>>> model = TinyLM(len(vocab), context_size=2, seed=0)
>>> losses = fit(model, ids, steps=200, lr=1.0)
>>> bool(losses[-1] < 0.5 * losses[0])
True
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from l02.decoding import sample_next_token

from .metrics import log_softmax

__all__ = [
    "SPECIAL_TOKENS",
    "Linear",
    "TinyLM",
    "Vocabulary",
    "cross_entropy_and_grad",
    "fit",
    "generate",
    "language_model_loss",
    "numerical_gradients",
    "sgd_step",
]

SPECIAL_TOKENS = ("[PAD]", "[BOS]", "[EOS]", "[user]", "[assistant]")
"""Special tokens of the toy vocabularies, in id order."""

Grads = dict[str, np.ndarray]


class Vocabulary:
    """A whitespace word vocabulary with special tokens.

    Real LLMs use byte-level BPE (Lecture 01); splitting on spaces keeps the
    toy examples of this lecture readable.

    Parameters
    ----------
    tokens : sequence of str
        Every token, in id order.

    Attributes
    ----------
    tokens : tuple of str
        Token strings; ``tokens[i]`` has id ``i``.
    """

    def __init__(self, tokens: Iterable[str]):
        self.tokens = tuple(tokens)
        self._ids = {t: i for i, t in enumerate(self.tokens)}

    @classmethod
    def build(cls, texts: Iterable[str], specials: tuple[str, ...] = SPECIAL_TOKENS) -> Vocabulary:
        """Collect the words of some texts after the special tokens.

        Parameters
        ----------
        texts : iterable of str
            Texts to read words from.
        specials : tuple of str, default SPECIAL_TOKENS
            Tokens that get the first ids.

        Returns
        -------
        Vocabulary
            Special tokens, then the remaining words in sorted order.
        """
        words = sorted({w for text in texts for w in text.split()} - set(specials))
        return cls([*specials, *words])

    def __len__(self) -> int:
        """Return the vocabulary size ``V``."""
        return len(self.tokens)

    def id(self, token: str) -> int:
        """Return the id of one token."""
        return self._ids[token]

    @property
    def pad_id(self) -> int:
        """Id of ``[PAD]``."""
        return self._ids["[PAD]"]

    def encode(self, text: str) -> list[int]:
        """Split on whitespace and map every word to its id.

        Raises
        ------
        KeyError
            If a word is not in the vocabulary; there is no unknown token.
        """
        return [self._ids[w] for w in text.split()]

    def decode(self, ids: Iterable[int]) -> str:
        """Join the words of some ids with spaces."""
        return " ".join(self.tokens[i] for i in ids)


class Linear:
    """Affine map ``y = x W + b`` with a backward pass.

    Parameters
    ----------
    d_in, d_out : int
        Input and output widths.
    rng : numpy.random.Generator
        Source of randomness; ``W`` is drawn from N(0, 1/d_in).

    Attributes
    ----------
    W : numpy.ndarray of shape (d_in, d_out)
    b : numpy.ndarray of shape (d_out,)
    """

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator):
        self.W = rng.normal(0.0, 1.0 / np.sqrt(d_in), (d_in, d_out))
        self.b = np.zeros(d_out)

    @classmethod
    def from_weights(cls, W: np.ndarray, b: np.ndarray) -> Linear:
        """Build a layer from existing weights (copied)."""
        layer = cls.__new__(cls)
        layer.W, layer.b = W.copy(), b.copy()
        return layer

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the layer to ``x`` of shape (..., d_in)."""
        return x @ self.W + self.b

    def parameters(self) -> Grads:
        """Return the trainable arrays, by name."""
        return {"W": self.W, "b": self.b}

    def backward(self, x: np.ndarray, grad_out: np.ndarray) -> tuple[np.ndarray, Grads]:
        """Propagate the gradient of the output back to the input and weights.

        Parameters
        ----------
        x : numpy.ndarray of shape (..., d_in)
            Input of the forward pass.
        grad_out : numpy.ndarray of shape (..., d_out)
            Gradient of the loss with respect to the output.

        Returns
        -------
        grad_x : numpy.ndarray of shape (..., d_in)
            Gradient with respect to the input.
        grads : dict of str to numpy.ndarray
            Gradients with respect to ``W`` and ``b``.
        """
        x2, g2 = x.reshape(-1, x.shape[-1]), grad_out.reshape(-1, grad_out.shape[-1])
        return grad_out @ self.W.T, {"W": x2.T @ g2, "b": g2.sum(axis=0)}


@dataclass
class ForwardCache:
    """Intermediate values of :meth:`TinyLM.forward` needed by the backward pass."""

    windows: np.ndarray
    x: np.ndarray
    h: np.ndarray


class TinyLM:
    """A fixed-window neural language model (Bengio et al., 2003).

    Parameters
    ----------
    vocab_size : int
        Number of tokens ``V``.
    context_size : int, default 4
        Number of previous tokens ``c`` each prediction sees.
    d_embed : int, default 16
        Embedding width ``d_e``.
    d_hidden : int, default 64
        Hidden width ``d_h``.
    pad_id : int, default 0
        Token used to fill the window before the start of a sequence.
    seed : int, default 0
        Seed for weight initialization.

    Attributes
    ----------
    embedding : numpy.ndarray of shape (vocab_size, d_embed)
        Token embeddings ``E``.
    hidden : Linear
        ``(c d_e) -> d_h`` layer; may be replaced by a LoRA layer.
    output : Linear
        ``d_h -> V`` layer; may be replaced by a LoRA layer.
    train_embedding : bool
        Whether :meth:`backward` returns a gradient for `embedding`.
    """

    def __init__(
        self,
        vocab_size: int,
        context_size: int = 4,
        d_embed: int = 16,
        d_hidden: int = 64,
        pad_id: int = 0,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        self.context_size = context_size
        self.d_hidden = d_hidden
        self.pad_id = pad_id
        self.embedding = rng.normal(0.0, 1.0, (vocab_size, d_embed))
        self.hidden = Linear(context_size * d_embed, d_hidden, rng)
        self.output = Linear(d_hidden, vocab_size, rng)
        self.train_embedding = True

    def windows(self, ids: np.ndarray) -> np.ndarray:
        """Return the context window of every position, most recent token first.

        Parameters
        ----------
        ids : numpy.ndarray of int, shape (..., n)
            Token ids.

        Returns
        -------
        numpy.ndarray of int, shape (..., n, context_size)
            ``windows[..., t, j]`` is the token ``j`` places before ``t``, or
            `pad_id` before the start of the sequence.
        """
        pad = np.full((*ids.shape[:-1], self.context_size - 1), self.pad_id)
        padded = np.concatenate([pad, ids], axis=-1)
        view = np.lib.stride_tricks.sliding_window_view(padded, self.context_size, axis=-1)
        return view[..., ::-1]

    def forward(self, ids: np.ndarray) -> tuple[np.ndarray, ForwardCache]:
        """Compute next-token logits and keep what the backward pass needs.

        Parameters
        ----------
        ids : numpy.ndarray of int, shape (..., n)
            Token ids, optionally with a leading batch dimension.

        Returns
        -------
        logits : numpy.ndarray of shape (..., n, vocab_size)
            Row ``t`` scores the token at position ``t + 1``.
        cache : ForwardCache
            Inputs to every layer.
        """
        windows = self.windows(ids)
        x = self.embedding[windows].reshape(*windows.shape[:-1], -1)
        h = np.tanh(self.hidden(x))
        return self.output(h), ForwardCache(windows, x, h)

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        """Return the logits of :meth:`forward`."""
        return self.forward(ids)[0]

    def hidden_states(self, ids: np.ndarray) -> np.ndarray:
        """Return the hidden layer ``h`` of every position, shape (..., n, d_hidden)."""
        return self.forward(ids)[1].h

    def trainable_parameters(self) -> Grads:
        """Return every array that :meth:`backward` computes a gradient for.

        Returns
        -------
        dict of str to numpy.ndarray
            The arrays themselves (not copies), so that updating them in
            place updates the model. Keys are ``"embedding"``, then
            ``"hidden.<name>"`` and ``"output.<name>"``.
        """
        params = {"embedding": self.embedding} if self.train_embedding else {}
        for layer_name in ("hidden", "output"):
            layer = getattr(self, layer_name)
            params.update({f"{layer_name}.{k}": v for k, v in layer.parameters().items()})
        return params

    def num_trainable_parameters(self) -> int:
        """Return the number of weights that training updates."""
        return sum(p.size for p in self.trainable_parameters().values())

    def backward(self, cache: ForwardCache, dlogits: np.ndarray) -> Grads:
        """Backpropagate a gradient of the logits to every trainable weight.

        Parameters
        ----------
        cache : ForwardCache
            The cache returned by :meth:`forward`.
        dlogits : numpy.ndarray of shape (..., n, vocab_size)
            Gradient of the loss with respect to the logits.

        Returns
        -------
        dict of str to numpy.ndarray
            One gradient per entry of :meth:`trainable_parameters`, same
            shapes.
        """
        dh, out_grads = self.output.backward(cache.h, dlogits)
        dpre = dh * (1.0 - cache.h**2)  # through tanh
        dx, hidden_grads = self.hidden.backward(cache.x, dpre)
        grads: Grads = {}
        if self.train_embedding:
            d_embed = self.embedding.shape[1]
            grads["embedding"] = np.zeros_like(self.embedding)
            np.add.at(grads["embedding"], cache.windows.ravel(), dx.reshape(-1, d_embed))
        grads.update({f"hidden.{k}": v for k, v in hidden_grads.items()})
        grads.update({f"output.{k}": v for k, v in out_grads.items()})
        return grads


def cross_entropy_and_grad(
    logits: np.ndarray, targets: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """Weighted mean cross-entropy and its gradient with respect to the logits.

    Parameters
    ----------
    logits : numpy.ndarray of shape (..., n, V)
        Next-token scores.
    targets : numpy.ndarray of int, shape (..., n)
        Correct next tokens.
    weights : numpy.ndarray of shape (..., n), optional
        Weight of every position, typically a 0/1 loss mask. Defaults to 1
        everywhere.

    Returns
    -------
    loss : float
        ``-sum(w * log p(target)) / sum(w)``, in nats.
    dlogits : numpy.ndarray of shape (..., n, V)
        ``(softmax - one_hot) * w / sum(w)``.

    Raises
    ------
    ValueError
        If every weight is zero.
    """
    weights = np.ones(targets.shape) if weights is None else np.asarray(weights, dtype=float)
    total = weights.sum()
    if total <= 0:
        raise ValueError("at least one position must have a positive weight")
    log_probs = log_softmax(logits)
    target_log_probs = np.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
    loss = -(weights * target_log_probs).sum() / total
    one_hot = np.eye(logits.shape[-1])[targets]
    dlogits = (np.exp(log_probs) - one_hot) * (weights / total)[..., None]
    return float(loss), dlogits


def language_model_loss(
    model: TinyLM, ids: np.ndarray, loss_mask: np.ndarray | None = None
) -> tuple[float, Grads]:
    """Next-token loss of a sequence (or batch) and the gradient of every weight.

    Parameters
    ----------
    model : TinyLM
        The model to evaluate.
    ids : numpy.ndarray of int, shape (..., n)
        Token ids. Positions ``0..n-2`` are inputs and ``1..n-1`` targets,
        all predicted in parallel (teacher forcing).
    loss_mask : numpy.ndarray of shape (..., n), optional
        Which tokens count as targets; ``loss_mask[..., 0]`` is ignored
        because the first token is never predicted.

    Returns
    -------
    loss : float
        Mean cross-entropy over the counted target tokens.
    grads : dict of str to numpy.ndarray
        Gradient for every trainable weight.
    """
    logits, cache = model.forward(ids[..., :-1])
    weights = None if loss_mask is None else loss_mask[..., 1:]
    loss, dlogits = cross_entropy_and_grad(logits, ids[..., 1:], weights)
    return loss, model.backward(cache, dlogits)


def sgd_step(model: TinyLM, grads: Grads, lr: float) -> None:
    """Update the trainable weights in place: ``w <- w - lr * grad``."""
    params = model.trainable_parameters()
    for name, grad in grads.items():
        params[name] -= lr * grad


def fit(
    model: TinyLM,
    ids: np.ndarray,
    steps: int,
    lr: float,
    loss_mask: np.ndarray | None = None,
) -> list[float]:
    """Train with full-batch gradient descent on the next-token loss.

    Parameters
    ----------
    model : TinyLM
        Model to train in place.
    ids : numpy.ndarray of int, shape (..., n)
        Training sequence or batch of equal-length sequences.
    steps : int
        Number of gradient steps.
    lr : float
        Learning rate.
    loss_mask : numpy.ndarray of shape (..., n), optional
        Which tokens count as targets (see :func:`language_model_loss`).

    Returns
    -------
    list of float
        The loss before every step.
    """
    losses = []
    for _ in range(steps):
        loss, grads = language_model_loss(model, ids, loss_mask)
        sgd_step(model, grads, lr)
        losses.append(loss)
    return losses


def generate(
    model: TinyLM,
    prompt: list[int],
    max_new_tokens: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
    stop_id: int | None = None,
) -> list[int]:
    """Extend a prompt one sampled token at a time.

    Parameters
    ----------
    model : TinyLM
        Trained model.
    prompt : list of int
        Tokens to continue.
    max_new_tokens : int
        Maximum number of tokens to add.
    rng : numpy.random.Generator
        Source of randomness.
    temperature : float, default 1.0
        Sampling temperature; 0 for greedy decoding.
    stop_id : int, optional
        Stop right after generating this token.

    Returns
    -------
    list of int
        The prompt followed by the generated tokens.
    """
    tokens = list(prompt)
    for _ in range(max_new_tokens):
        next_id = sample_next_token(model(np.array(tokens))[-1], rng, temperature)
        tokens.append(next_id)
        if next_id == stop_id:
            break
    return tokens


def numerical_gradients(model: TinyLM, loss_fn: Callable[[], float], eps: float = 1e-6) -> Grads:
    """Estimate the gradient of every trainable weight by finite differences.

    Gradient checking is how hand-written backward passes are tested: each
    weight is nudged by ``±eps`` and the change in the loss is measured.
    It costs two loss evaluations per weight, so it is only usable on tiny
    models.

    Parameters
    ----------
    model : TinyLM
        Model whose :meth:`TinyLM.trainable_parameters` are perturbed in place
        (and restored).
    loss_fn : callable
        Recomputes the loss from the current weights.
    eps : float, default 1e-6
        Perturbation size.

    Returns
    -------
    dict of str to numpy.ndarray
        Central differences ``(L(w + eps) - L(w - eps)) / (2 eps)``, keyed
        like :meth:`TinyLM.trainable_parameters`.
    """
    grads: Grads = {}
    for name, param in model.trainable_parameters().items():
        grad = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + eps
            plus = loss_fn()
            param[idx] = original - eps
            minus = loss_fn()
            param[idx] = original
            grad[idx] = (plus - minus) / (2 * eps)
        grads[name] = grad
    return grads
