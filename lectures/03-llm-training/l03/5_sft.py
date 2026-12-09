r"""Supervised finetuning: chat templates and loss masking.

A pretrained model continues text; asked whether a teddy bear can go in
the washing machine, it may well reply with more facts about teddy bears,
because that is what text on the internet does. Supervised finetuning (SFT)
changes this behaviour by training on examples of the behaviour we want:
conversations in which an assistant answers a user. When those
conversations are instructions and their answers, SFT is called
*instruction tuning* [1]_.

The objective is still next-token prediction, with two changes:

- **A chat template** turns a conversation into one token sequence, with
  special tokens marking who speaks. This module uses the layout of the
  lecture's end-to-end example::

      [BOS] [user] is my bear cute ? [assistant] yes , very cute [EOS]

  Released models each define their own template (ChatML's
  ``<|im_start|>``, Llama's ``<|start_header_id|>``, ...), and a model
  must be prompted with the template it was trained with.
- **Loss masking**: the loss is computed only on the assistant's tokens
  (and the ``[EOS]`` that ends its turn). The user's words are context the
  model conditions on, not text it should learn to produce.

Notes
-----
With a 0/1 mask :math:`m_t` that is 1 on assistant tokens, the SFT loss is

.. math::

    \mathcal{L}_{SFT}(\theta) = -\frac{\sum_t m_t \log p_\theta(x_t \mid x_{<t})}
                                     {\sum_t m_t}.

At inference the conversation is rendered up to and including the
``[assistant]`` tag, and the model generates until it emits ``[EOS]``.
Libraries implement the mask by setting the label of masked positions to
an ignore index (``-100`` in PyTorch and Hugging Face).

References
----------
.. [1] J. Wei et al., "Finetuned Language Models Are Zero-Shot Learners",
   ICLR 2022. https://arxiv.org/abs/2109.01652

Examples
--------
>>> vocab = Vocabulary.build(["is my bear cute ? yes , very cute"])
>>> chat = [("user", "is my bear cute ?"), ("assistant", "yes , very cute")]
>>> ids, mask = render_chat(chat, vocab)
>>> vocab.decode(ids)
'[BOS] [user] is my bear cute ? [assistant] yes , very cute [EOS]'
>>> mask
[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
"""

from __future__ import annotations

import numpy as np

from .tiny_lm import TinyLM, Vocabulary, generate

__all__ = ["ROLES", "pad_batch", "render_chat", "render_prompt", "respond"]

ROLES = ("user", "assistant")
"""Speakers of a conversation; each has a ``[role]`` token."""

Message = tuple[str, str]
"""A ``(role, content)`` pair."""


def render_chat(messages: list[Message], vocab: Vocabulary) -> tuple[list[int], list[int]]:
    """Turn a conversation into token ids and a loss mask.

    Parameters
    ----------
    messages : list of (str, str)
        ``(role, content)`` pairs, with role ``"user"`` or ``"assistant"``.
    vocab : Vocabulary
        Must contain the role tokens, ``[BOS]`` and ``[EOS]``.

    Returns
    -------
    ids : list of int
        ``[BOS]``, then for every message its role token and content;
        assistant messages end with ``[EOS]``.
    mask : list of int
        1 on assistant content and its ``[EOS]``, 0 elsewhere.

    Raises
    ------
    ValueError
        If a role is not in :data:`ROLES`.
    """
    ids, mask = [vocab.id("[BOS]")], [0]
    for role, content in messages:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
        ids.append(vocab.id(f"[{role}]"))
        mask.append(0)
        body = vocab.encode(content)
        if role == "assistant":
            body.append(vocab.id("[EOS]"))
        ids.extend(body)
        mask.extend([int(role == "assistant")] * len(body))
    return ids, mask


def render_prompt(messages: list[Message], vocab: Vocabulary) -> list[int]:
    """Render a conversation and open the assistant's turn, ready for generation.

    Parameters
    ----------
    messages : list of (str, str)
        The conversation so far, usually ending with a user message.
    vocab : Vocabulary
        Vocabulary with the template's special tokens.

    Returns
    -------
    list of int
        The rendered conversation followed by ``[assistant]``.
    """
    return render_chat(messages, vocab)[0] + [vocab.id("[assistant]")]


def pad_batch(
    sequences: list[list[int]], masks: list[list[int]], pad_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad sequences of different lengths into one batch.

    Parameters
    ----------
    sequences : list of list of int
        Token ids of every example.
    masks : list of list of int
        Loss mask of every example, same lengths as `sequences`.
    pad_id : int
        Token used for padding.

    Returns
    -------
    ids : numpy.ndarray of int, shape (B, n_max)
        Padded token ids.
    mask : numpy.ndarray of int, shape (B, n_max)
        Padded loss masks; padding is never a target.
    """
    n_max = max(len(s) for s in sequences)
    ids = np.full((len(sequences), n_max), pad_id, dtype=int)
    mask = np.zeros((len(sequences), n_max), dtype=int)
    for i, (seq, m) in enumerate(zip(sequences, masks, strict=True)):
        ids[i, : len(seq)] = seq
        mask[i, : len(m)] = m
    return ids, mask


def respond(
    model: TinyLM,
    vocab: Vocabulary,
    messages: list[Message],
    rng: np.random.Generator,
    max_new_tokens: int = 30,
    temperature: float = 0.0,
) -> str:
    """Generate the assistant's reply to a conversation.

    Parameters
    ----------
    model : TinyLM
        A finetuned model.
    vocab : Vocabulary
        Its vocabulary.
    messages : list of (str, str)
        The conversation so far.
    rng : numpy.random.Generator
        Source of randomness for sampling.
    max_new_tokens : int, default 30
        Maximum length of the reply.
    temperature : float, default 0.0
        Sampling temperature; 0 for greedy decoding.

    Returns
    -------
    str
        The reply, without the closing ``[EOS]``.
    """
    prompt = render_prompt(messages, vocab)
    eos = vocab.id("[EOS]")
    out = generate(model, prompt, max_new_tokens, rng, temperature, stop_id=eos)
    reply = out[len(prompt) :]
    return vocab.decode(reply[:-1] if reply and reply[-1] == eos else reply)
