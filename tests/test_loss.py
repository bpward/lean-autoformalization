import math

import torch

from src.retrieval.loss import ContrastiveLoss


def test_perfectly_aligned_pairs_give_near_zero_loss():
    """Matching, mutually orthogonal pairs give loss near 0 and accuracy 1."""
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
    """The learned temperature is connected to the loss: after backward() its gradient exists."""
    loss_fn = ContrastiveLoss()
    q = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    d = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    loss, _ = loss_fn(q, d, torch.arange(6))
    loss.backward()
    assert loss_fn.log_scale.grad is not None


# ---- hard negatives ----------------------------------------------------------

def _same_vectors():
    """Four identical unit vectors, so all scores tie and the model can only guess."""
    return torch.full((4, 4), 0.5)        # identical unit vectors: pure guessing


def test_hard_negatives_add_candidates():
    """With B=4 and 4 harmless negatives, each query guesses among 8 candidates
    (log 8); the declaration->query direction still has 4 (log 4)."""
    v = _same_vectors()
    loss, _ = ContrastiveLoss()(v, v, torch.arange(4), v, torch.arange(4),
                                torch.tensor([10, 11, 12, 13]))
    assert abs(loss.item() - (math.log(8) + math.log(4)) / 2) < 1e-4


def test_negative_that_is_anothers_gold_is_masked():
    """Negative 0 has corpus id 1, which is the gold of query 1: for query 1 that
    column is a correct answer, so it is dropped (7 candidates instead of 8)."""
    v = _same_vectors()
    loss, _ = ContrastiveLoss()(v, v, torch.arange(4), v, torch.arange(4),
                                torch.tensor([1, 11, 12, 13]))
    expected = ((3 * math.log(8) + math.log(7)) / 4 + math.log(4)) / 2
    assert abs(loss.item() - expected) < 1e-4


def test_missing_negatives_are_ignored():
    """neg_id = -1 means 'no negative for this pair': the column is masked for
    everyone, so the loss equals the one without negatives."""
    v = _same_vectors()
    loss, _ = ContrastiveLoss()(v, v, torch.arange(4), v, torch.arange(4),
                                -torch.ones(4, dtype=torch.long))
    assert abs(loss.item() - math.log(4)) < 1e-4


def test_negative_masking_respects_groups():
    """Queries 0 and 1 share text (group 0). Negative 0 is the gold of pair 1,
    which is a correct answer for BOTH queries, so it is masked for both."""
    v = _same_vectors()
    group = torch.tensor([0, 0, 1, 2])
    loss, _ = ContrastiveLoss()(v, v, group, v, torch.tensor([5, 6, 7, 8]),
                                torch.tensor([6, 11, 12, 13]))
    loss_q = (2 * math.log(6) + 2 * math.log(8)) / 4
    loss_d = (2 * math.log(3) + 2 * math.log(4)) / 4
    assert abs(loss.item() - (loss_q + loss_d) / 2) < 1e-4


def test_negative_vectors_receive_gradients():
    """Hard-negative vectors take part in the loss: after backward() they have a nonzero gradient."""
    q = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    d = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    neg = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1).requires_grad_()
    loss, _ = ContrastiveLoss()(q, d, torch.arange(6), neg, torch.arange(6),
                                torch.arange(10, 16))
    loss.backward()
    assert neg.grad is not None and neg.grad.abs().sum() > 0