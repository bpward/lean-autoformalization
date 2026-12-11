"""The contrastive (InfoNCE) loss for training the retriever.

Given B (query, declaration) pairs, each query should score highest against its
own declaration among the B declarations in the batch, and each declaration
should score highest against its own query among the B queries.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ContrastiveLoss(nn.Module):
    """Symmetric InfoNCE loss with in-batch negatives, optional mined hard negatives, and a learned temperature."""
    def __init__(self, init_temperature=0.05, max_scale=100.0):
        """Create the learned scale (1 / temperature), starting at 20 and never above max_scale."""
        super().__init__()
        # Similarities lie between -1 and 1; multiplying by `scale` (= 1 /
        # temperature) sharpens the softmax. It is learned, stored as a log so
        # it stays positive. Start at 1 / 0.05 = 20.
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))
        self.max_log_scale = math.log(max_scale)   # never sharper than 100

    def forward(self, q, d, group, neg=None, gold_id=None, neg_id=None):
        """q, d: (B, D) unit-length vectors. group: (B,) ints; pairs whose
        queries have identical text share a group id.

        Optional hard negatives: neg (B, D) is one extra declaration vector per
        query, with corpus ids neg_id (B,) (-1 = no negative for this pair) and
        gold_id (B,) the corpus ids of the correct declarations. Every query is
        then scored against 2B candidates: the B golds and the B negatives.
        A candidate is masked out for a query when it is actually a correct
        answer for it: a negative whose corpus id equals the gold of any query
        in the same group.

        Returns (loss, accuracy). accuracy is the fraction of queries whose
        best-scoring candidate is their own declaration.
        """
        batch = len(group)
        scale = self.log_scale.clamp(max=self.max_log_scale).exp()

        # logits[i, j] = scaled similarity of query i with declaration j.
        logits = scale * (q @ d.T)                                  # (B, B)

        # If query j has the same text as query i, declaration j is an equally
        # correct answer for query i, so it must not count as a wrong one.
        # (The diagonal is never masked: that is the pair itself.)
        same_group = group[:, None] == group[None, :]
        identity = torch.eye(batch, dtype=torch.bool, device=group.device)
        logits = logits.masked_fill(same_group & ~identity, float("-inf"))

        # Correct answer for row i is column i.
        target = torch.arange(batch, device=group.device)
        loss_d = F.cross_entropy(logits.T, target)     # declaration -> query

        all_logits = logits
        if neg is not None:
            neg_logits = scale * (q @ neg.T)                        # (B, B)
            # is_gold[k, j]: negative j is the gold of pair k
            is_gold = gold_id[:, None] == neg_id[None, :]
            # hit[i, j]: negative j is the gold of SOME pair in query i's group
            hit = (same_group.float() @ is_gold.float()) > 0
            missing = (neg_id < 0)[None, :]            # pairs with no negative
            neg_logits = neg_logits.masked_fill(hit | missing, float("-inf"))
            all_logits = torch.cat([logits, neg_logits], dim=1)     # (B, 2B)

        loss_q = F.cross_entropy(all_logits, target)   # query -> candidates
        accuracy = (all_logits.argmax(dim=1) == target).float().mean()
        return (loss_q + loss_d) / 2, accuracy