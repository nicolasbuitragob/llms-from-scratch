"""Focused test scaffold for Chapter 2.7 to 2.8: token and positional embeddings.

Fill in every `None  # predict` blank before running pytest.
"""

import pytest
import torch

from student.ch02.embeddings import InputEmbeddings


def test_token_lookup_equals_weight_row():
    emb = InputEmbeddings(vocab_size=10, embedding_dim=4, context_length=6)
    token_id = torch.tensor([3])

    looked_up = emb.token_emb(token_id)
    # [1,2,3,4]

    assert looked_up.shape == (1,4)   # predict
    assert torch.equal(looked_up[0], emb.token_emb.weight[3])  # predict row index


def test_token_embedding_shape():
    emb = InputEmbeddings(vocab_size=20, embedding_dim=8, context_length=6)
    token_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    token_vectors = emb.token_emb(token_ids)

    assert token_vectors.shape == (2,4,8)  # predict


def test_position_embedding_shape():
    emb = InputEmbeddings(vocab_size=20, embedding_dim=8, context_length=6)
    positions = torch.arange(4)

    pos_vectors = emb.pos_emb(positions)

    assert pos_vectors.shape == (4,8)  # predict


def test_input_embeddings_sum_shape_and_broadcasting():
    emb = InputEmbeddings(vocab_size=20, embedding_dim=8, context_length=6)
    token_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
 

    out = emb(token_ids)

    assert out.shape == (2,4,8)   # predict


    # Batch item 0, sequence position 2: which token row + which position row?
    expected_vec = emb.token_emb.weight[3] + emb.pos_emb.weight[2]  # predict both indices
    assert torch.allclose(out[0, 2], expected_vec)


def test_sequence_longer_than_context_raises():
    emb = InputEmbeddings(vocab_size=20, embedding_dim=8, context_length=4)
    too_long = torch.tensor([[1, 2, 3, 4, 5]])

    with pytest.raises(ValueError):
        emb(too_long)
