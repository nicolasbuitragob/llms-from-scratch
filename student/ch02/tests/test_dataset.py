"""Focused test scaffold for Chapter 2.6: GPTDatasetV1 and DataLoader.

Fill in every `None  # predict` blank before running pytest.
"""

import pytest

from student.ch02.dataset import GPTDatasetV1, create_dataloader_v1


def test_shifted_pair_values():
    dataset = GPTDatasetV1(token_ids=[5, 9, 12, 4, 7], context_length=3, stride=1)

    x0, y0 = dataset[0]
    x1, y1 = dataset[1]

    assert x0.tolist() == [5,9,12]  # predict
    assert y0.tolist() == [9,12,4]  # predict
    assert x1.tolist() == [9,12,4]  # predict
    assert y1.tolist() == [12,4,7]  # predict


@pytest.mark.parametrize(
    "token_ids,context_length,stride,expected_len",
    [
        ([1, 2, 3, 4, 5, 6], 3, 1, None),  # predict
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 3, 2, None),  # predict
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 3, 3, None),  # predict
    ],
)
def test_dataset_length_depends_on_stride(token_ids, context_length, stride, expected_len):
    dataset = GPTDatasetV1(token_ids=token_ids, context_length=context_length, stride=stride)
    assert len(dataset) == expected_len


def test_dataset_item_shape_and_dtype():
    dataset = GPTDatasetV1(token_ids=[10, 20, 30, 40, 50], context_length=4, stride=1)
    x, y = dataset[0]

    assert x.shape == None  # predict
    assert y.shape == None  # predict
    assert x.dtype == None  # predict
    assert y.dtype == None  # predict


def test_dataloader_batch_shape():
    loader = create_dataloader_v1()
    inputs, targets = next(iter(loader))

    assert inputs.shape == None  # predict
    assert targets.shape == None  # predict
    assert inputs[0].tolist() == None  # predict
    assert targets[0].tolist() == None  # predict
