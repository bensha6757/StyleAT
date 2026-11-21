"""Shared evaluation helpers: threshold calibration on LFW and robust accuracy under BoundStyle."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from boundstyle.attack import CropFailure
from boundstyle.data import parse_lfw_pairs, read_bgr, fr_transform
from boundstyle.fr_models import extract_features
from boundstyle.latents import load_latent
from boundstyle.metrics import threshold_at_fpr

# Latent files tried for evaluation images, in order (as in the original evaluation code).
EVAL_LATENT_FILES = ['505_init_w.pt', '150_init_w.pt']


class _Images(Dataset):
    def __init__(self, root, names):
        self.root, self.names = root, names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return fr_transform(read_bgr(os.path.join(self.root, self.names[i])))


@torch.no_grad()
def calibrate_thresholds(model, pairs_file, crops_root, fpr_targets=(0.01, 0.001), batch_size=2048, device='cuda'):
    """Thresholds at the given FPRs on LFW's 6,000 pairs (10 folds of 600).

    ``batch_size`` 2048 matches FaceX-Zoo's ``test_lfw`` (used by the original training validation): the
    batch size changes the cuDNN kernels and hence the features in the last bits, so it is kept identical."""
    pairs = parse_lfw_pairs(pairs_file)
    names = sorted({n for p in pairs for n in p[:2]})
    feats = {}
    loader = DataLoader(_Images(crops_root, names), batch_size=batch_size, num_workers=4)
    i = 0
    for batch in loader:
        for f in extract_features(model, batch.to(device)).cpu().numpy():
            feats[names[i]] = f
            i += 1
    scores = [float(feats[a] @ feats[b]) for a, b, _ in pairs]
    labels = [y for _, _, y in pairs]
    folds = [k // 600 for k in range(len(pairs))]
    return threshold_at_fpr(scores, labels, folds, fpr_targets=fpr_targets)


def attack_batch(attack, load_latent_fn, images1, names1, keys):
    """Attack a batch, dropping pairs whose generated face cannot be detected.

    ``load_latent_fn(image_name)`` returns the [1, 16, 512] latent of an image; pairs whose latent is
    missing are excluded as well.  Returns (kept indices, adversarial images or None, excluded keys)."""
    keep, excluded = [], []
    for i, n in enumerate(names1):
        try:
            load_latent_fn(n)
            keep.append(i)
        except FileNotFoundError as e:
            print(f'excluding {keys[i]}: {e}')
            excluded.append(keys[i])
    while keep:
        try:
            lat = torch.cat([load_latent_fn(names1[i]) for i in keep]).to(attack.device)
            adv, _ = attack(lat, images1[keep], [names1[i] for i in keep])
            return keep, adv, excluded
        except CropFailure as e:
            excluded.append(keys[keep[e.index]])
            keep.pop(e.index)
    return [], None, excluded


def pair_features(model, images1, images2):
    """Features of both sides of a batch of pairs, computed in ONE forward pass on [images1; images2].

    The original evaluation stacked the two halves into a single batch; separate passes pick different
    cuDNN kernels and change cosines by ~1e-4, which can flip pairs that sit at a threshold.
    Features are left unnormalised (the cosine does not need it), again as in the original.
    """
    f = extract_features(model, torch.cat((images1, images2), dim=0), normalize=False)
    return f[:len(images1)], f[len(images1):]


def resize(x, size):
    return x if x.shape[-1] == size else F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)


def robust_similarities(attack, loader, latents_dir, eval_models, device='cuda', on_batch=None,
                        latent_files=None):
    """Attack every positive pair in ``loader`` (a :class:`boundstyle.data.PairsDataset` loader).

    ``eval_models`` maps name -> (model, input_size).  ``attack=None`` gives clean similarities.
    Returns ({name: [(key, cosine)]}, excluded keys).
    """
    sims = {name: [] for name in eval_models}
    excluded_all = []
    for img1, img2, keys, names1 in loader:
        img1, img2 = img1.to(device), img2.to(device)
        if attack is None:
            keep, adv = list(range(len(keys))), img1
        else:
            files = latent_files or EVAL_LATENT_FILES
            keep, adv, excluded = attack_batch(attack, lambda n: load_latent(latents_dir, n, filenames=files),
                                               img1, list(names1), list(keys))
            excluded_all += excluded
            if not keep:
                continue
            if on_batch is not None:
                on_batch(attack, [keys[i] for i in keep])
        with torch.no_grad():
            for name, (model, size) in eval_models.items():
                f_adv, f_ref = pair_features(model, resize(adv, size), resize(img2[keep], size))
                for i, v in zip(keep, F.cosine_similarity(f_adv, f_ref).tolist()):
                    sims[name].append((keys[i].replace('.jpg', ''), v))
    return sims, excluded_all


def accuracy_at(sims, threshold):
    values = np.array([v for _, v in sims])
    return 100.0 * float((values >= threshold).mean()) if len(values) else float('nan'), len(values)
