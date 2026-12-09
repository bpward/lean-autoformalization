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
    def __init__(self, init_temperature=0.05, max_scale=100.0):
        super().__init__()
        # Similarities lie between -1 and 1; multiplying by `scale` (= 1 /
        # temperature) sharpens the softmax. It is learned, stored as a log so
        # it stays positive. Start at 1 / 0.05 = 20.
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))
        self.max_log_scale = math.log(max_scale)   # never sharper than 100

    def forward(self, q, d, group):
        """q, d: (B, D) unit-length vectors. group: (B,) ints; pairs whose
        queries have identical text share a group id.

        Returns (loss, accuracy). accuracy is the fraction of queries whose
        best-scoring declaration in the batch is their own.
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
        loss_q = F.cross_entropy(logits, target)       # query -> declaration
        loss_d = F.cross_entropy(logits.T, target)     # declaration -> query
        accuracy = (logits.argmax(dim=1) == target).float().mean()
        return (loss_q + loss_d) / 2, accuracy