"""Online triplet loss with batch-hardest negatives (cosine distance)."""
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F


def hardest_negative_triplets(embeddings, labels, margin):
    """For every anchor-positive pair of the same label, pick the negative maximising
    ``d(a, p) - d(a, n) + margin`` (i.e. the closest other-identity sample), if that value is > 0.

    ``embeddings`` must be L2-normalised; d is the cosine distance 1 - <x, y>.
    Returns a LongTensor [T, 3] of (anchor, positive, negative) indices.
    """
    dist = (1 - embeddings.mm(embeddings.t())).cpu()
    labels = labels.cpu().numpy()
    triplets = []
    anchor_positive, negatives = None, None
    for label in set(labels):
        mask = labels == label
        idx = np.where(mask)[0]
        if len(idx) < 2:
            continue
        negatives = np.where(~mask)[0]
        anchor_positives = np.array(list(combinations(idx, 2)))
        ap_dist = dist[anchor_positives[:, 0], anchor_positives[:, 1]]
        for anchor_positive, d_ap in zip(anchor_positives, ap_dist):
            values = (d_ap - dist[torch.LongTensor([anchor_positive[0]]), torch.LongTensor(negatives)] + margin)
            values = values.data.cpu().numpy()
            hardest = int(np.argmax(values))
            if values[hardest] > 0:
                triplets.append([anchor_positive[0], anchor_positive[1], negatives[hardest]])
    if not triplets:  # degenerate batch: fall back to an arbitrary triplet (as in the original code)
        triplets.append([anchor_positive[0], anchor_positive[1], negatives[0]])
    return torch.LongTensor(np.array(triplets))


class HardestNegativeTripletLoss(torch.nn.Module):
    """mean over mined triplets of relu(d(a, p) - d(a, n) + margin), cosine distance.

    With the paper's margin (2.5 > max cosine-distance gap of 2) every pair yields a triplet,
    so this is the mean over all anchor-positive pairs with their hardest in-batch negative.
    """

    def __init__(self, margin=2.5):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings, labels):
        embeddings = F.normalize(embeddings)
        t = hardest_negative_triplets(embeddings, labels, self.margin).to(embeddings.device)
        d_ap = 1 - F.cosine_similarity(embeddings[t[:, 0]], embeddings[t[:, 1]])
        d_an = 1 - F.cosine_similarity(embeddings[t[:, 0]], embeddings[t[:, 2]])
        return F.relu(d_ap - d_an + self.margin).mean()
