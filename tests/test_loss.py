import math

import torch

from src.retrieval.loss import ContrastiveLoss


def test_perfectly_aligned_pairs_give_near_zero_loss():
    loss_fn = ContrastiveLoss()
    v = torch.eye(4)                      # four orthogonal unit vectors
    loss, acc = loss_fn(v, v, torch.arange(4))
    assert loss.item() < 1e-3
    assert acc.item() == 1.0


def test_uninformative_scores_give_log_batch_size():
    """If every declaration looks the same to every query, the best the model
    can do is guess: loss = log(B)."""
    loss_fn = ContrastiveLoss()
    v = torch.full((4, 4), 0.5)           # identical unit vectors
    loss, _ = loss_fn(v, v, torch.arange(4))
    assert abs(loss.item() - math.log(4)) < 1e-4


def test_same_group_pairs_are_not_counted_as_wrong_answers():
    """Rows 0 and 1 share a group, so each has only 3 candidates, not 4."""
    loss_fn = ContrastiveLoss()
    v = torch.full((4, 4), 0.5)
    loss, _ = loss_fn(v, v, torch.tensor([0, 0, 1, 2]))
    expected = (2 * math.log(3) + 2 * math.log(4)) / 4
    assert abs(loss.item() - expected) < 1e-4


def test_temperature_receives_a_gradient():
    loss_fn = ContrastiveLoss()
    q = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    d = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    loss, _ = loss_fn(q, d, torch.arange(6))
    loss.backward()
    assert loss_fn.log_scale.grad is not None