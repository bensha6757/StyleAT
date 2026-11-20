from itertools import combinations

import pytest
import torch
import torch.nn.functional as F

from styleat.losses import hardest_negative_triplets, HardestNegativeTripletLoss


def brute_force_loss(emb, labels, margin):
    emb = F.normalize(emb)
    d = 1 - emb @ emb.t()
    losses = []
    for lab in sorted(set(labels.tolist())):
        idx = [i for i in range(len(labels)) if labels[i] == lab]
        neg = [i for i in range(len(labels)) if labels[i] != lab]
        for a, p in combinations(idx, 2):
            vals = torch.stack([d[a, p] - d[a, n] + margin for n in neg])
            if vals.max() > 0:
                losses.append(F.relu(vals.max()))
    return torch.stack(losses).mean()


@pytest.mark.parametrize('seed', range(5))
def test_matches_brute_force_with_duplicated_identities(seed):
    g = torch.Generator().manual_seed(seed)
    labels = torch.tensor([0, 1, 2, 3, 0, 4])          # identity 0 duplicated (batch padding)
    labels2 = torch.cat([labels, labels])               # (anchors, positives) layout used in training
    emb = torch.randn(12, 32, generator=g)
    loss = HardestNegativeTripletLoss(2.5)(emb, labels2)
    assert loss.item() == pytest.approx(brute_force_loss(emb, labels2, 2.5).item(), rel=1e-6)


def test_margin_2_5_selects_a_triplet_for_every_pair():
    emb = F.normalize(torch.randn(8, 16))
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    t = hardest_negative_triplets(emb, labels, 2.5)
    assert len(t) == 4
    for a, p, n in t.tolist():
        assert labels[a] == labels[p] != labels[n]


def test_hardest_negative_is_closest_other_identity():
    emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.9, 0.1], [-1.0, 0.0]])
    t = hardest_negative_triplets(F.normalize(emb), torch.tensor([0, 0, 1, 2]), 2.5)
    assert t.tolist() == [[0, 1, 2]]


def test_no_violation_falls_back_to_a_triplet():
    emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    t = hardest_negative_triplets(F.normalize(emb), torch.tensor([0, 0, 1]), 0.0)
    assert t.tolist() == [[0, 1, 2]]


def test_loss_is_differentiable():
    emb = torch.randn(8, 16, requires_grad=True)
    HardestNegativeTripletLoss()(emb, torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])).backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
