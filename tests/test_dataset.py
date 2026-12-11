import torch

from src.retrieval.dataset import collate


def test_collate_without_negatives():
    """3-element examples give the five basic tensors, padded to the longest text in the batch."""
    batch = collate([([1, 2, 3], [4, 5], 0), ([6], [7, 8, 9, 10], 1)])
    assert set(batch) == {"q_ids", "q_mask", "d_ids", "d_mask", "group"}
    assert batch["q_ids"].shape == (2, 3) and batch["d_ids"].shape == (2, 4)


def test_collate_with_negatives():
    """6-element examples (query, doc, group, negative, gold id, negative id)
    add the negative tensors, padded separately from the golds."""
    batch = collate([([1, 2], [3], 0, [4, 5, 6], 100, 200),
                     ([7], [8, 9], 1, [10], 101, -1)])
    assert batch["n_ids"].shape == (2, 3)
    assert batch["n_mask"].dtype == torch.bool
    assert batch["n_mask"].tolist() == [[True, True, True], [True, False, False]]
    assert batch["gold_id"].tolist() == [100, 101]
    assert batch["neg_id"].tolist() == [200, -1]