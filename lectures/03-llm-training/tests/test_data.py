from collections import Counter

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from l03.data import best_fit_pack, concatenate_and_chunk, mixture_epochs, sample_sources

BOS, EOS, PAD = 1, 2, 0


def make_documents(lengths):
    """Documents whose tokens are unique, so every token can be traced back."""
    docs, next_id = [], 10
    for n in lengths:
        docs.append(list(range(next_id, next_id + n)))
        next_id += n
    return docs


def wrapped(doc):
    return [BOS, *doc, EOS]


def is_contiguous_in_some_row(rows, piece):
    k = len(piece)
    return any(list(row[i : i + k]) == piece for row in rows for i in range(len(row) - k + 1))


def test_gpt3_common_crawl_is_seen_less_than_once():
    # GPT-3, Table 2.2: filtered Common Crawl has 410B tokens and a 60% weight
    # in a 300B-token run, so only 0.44 of it is ever seen.
    epochs = mixture_epochs(np.array([0.6]), total_tokens=300e9, unique_tokens=np.array([410e9]))
    assert round(float(epochs[0]), 2) == 0.44


def test_small_high_quality_sources_are_repeated():
    weights = np.array([0.5, 0.25, 0.25])
    epochs = mixture_epochs(weights, total_tokens=1e12, unique_tokens=np.array([2e12, 1e11, 5e10]))
    np.testing.assert_allclose(epochs, [0.25, 2.5, 5.0])


def test_sampled_sources_follow_the_mixture_weights():
    sources = sample_sources(np.array([0.7, 0.2, 0.1]), 20_000, np.random.default_rng(0))
    np.testing.assert_allclose(np.bincount(sources) / len(sources), [0.7, 0.2, 0.1], atol=0.01)


def test_concatenate_and_chunk_follows_the_lecture_layout():
    docs = [[10, 11], [12, 13, 14]]
    chunks = concatenate_and_chunk(docs, seq_len=4, bos_id=BOS, eos_id=EOS)
    # [BOS] 10 11 [EOS] [BOS] 12 13 14 [EOS] -> two full chunks, the last token is dropped
    np.testing.assert_array_equal(chunks, [[BOS, 10, 11, EOS], [BOS, 12, 13, 14]])


def test_concatenate_and_chunk_splits_documents_across_rows():
    docs = make_documents([3, 3, 3])
    chunks = concatenate_and_chunk(docs, seq_len=4, bos_id=BOS, eos_id=EOS)
    assert not all(is_contiguous_in_some_row(chunks, wrapped(d)) for d in docs)


def test_best_fit_matches_the_textbook_bin_packing():
    # wrapped lengths 6, 5, 4, 3 into rows of 8: 6 opens row 0, 5 opens row 1,
    # 4 fits nowhere and opens row 2, 3 goes to the fullest row that fits (row 1).
    docs = make_documents([4, 3, 2, 1])
    tokens, mask = best_fit_pack(docs, seq_len=8, bos_id=BOS, eos_id=EOS, pad_id=PAD)
    assert tokens.shape == (3, 8)
    assert mask.sum(axis=1).tolist() == [6, 8, 4]
    assert list(tokens[1, :8]) == wrapped(docs[1]) + wrapped(docs[3])


def test_best_fit_splits_only_documents_longer_than_a_row():
    docs = make_documents([10, 2])
    tokens, mask = best_fit_pack(docs, seq_len=8, bos_id=BOS, eos_id=EOS, pad_id=PAD)
    assert is_contiguous_in_some_row(tokens, wrapped(docs[1]))
    assert mask.sum() == len(wrapped(docs[0])) + len(wrapped(docs[1]))


@given(st.lists(st.integers(0, 30), min_size=1, max_size=15), st.integers(2, 16))
def test_best_fit_keeps_every_token_and_never_splits_a_short_document(lengths, seq_len):
    docs = make_documents(lengths)
    tokens, mask = best_fit_pack(docs, seq_len, bos_id=BOS, eos_id=EOS, pad_id=PAD)
    assert tokens.shape[1] == seq_len
    assert np.all(tokens[~mask] == PAD)
    assert Counter(tokens[mask].tolist()) == Counter(t for d in docs for t in wrapped(d))
    for doc in docs:
        if len(wrapped(doc)) <= seq_len:
            assert is_contiguous_in_some_row(tokens, wrapped(doc))
    # Padding only appears at the end of a row.
    assert np.all(np.diff(mask.astype(int), axis=1) <= 0)
