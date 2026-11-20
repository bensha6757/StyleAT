"""Pixel-space L-inf PGD used by StyleAT's L_AdvPix term."""
import torch
import torch.nn.functional as F

from boundstyle.data import FR_MEAN, FR_STD

PIXEL_MIN = (0 - FR_MEAN) / FR_STD
PIXEL_MAX = (255 - FR_MEAN) / FR_STD


def pixel_pgd(model, anchor, positive, eps, steps):
    """Random-start PGD that lowers cos(f(x_adv), f(positive)), within an L-inf ball around ``anchor``.

    Images (and ``eps``) are in the FR-normalised space ``(x - 127.5) / 128``, so ``eps=0.0941``
    corresponds to ~12/255 in pixel units.  The step size is ``eps / steps``.
    Note: as in the training runs behind the released checkpoints, the ball is centred on the
    *clean* anchor image (not on its BoundStyle edit).
    """
    alpha = eps / steps
    x = anchor.detach()
    positive = positive.detach()
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(PIXEL_MIN, PIXEL_MAX).detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        feats = model.forward(torch.cat((x_adv, positive), dim=0))
        b = x_adv.shape[0]
        f1, f2 = F.normalize(feats[:b], dim=1), F.normalize(feats[b:], dim=1)
        loss = F.cosine_similarity(f1, f2, dim=1).mean()
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv - alpha * grad.sign()
        x_adv = (x + (x_adv - x).clamp(-eps, eps)).clamp(PIXEL_MIN, PIXEL_MAX).detach()
    return x_adv
