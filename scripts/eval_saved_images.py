"""Evaluate already-attacked images saved on disk (deterministic; no attack is run).

Attacked images are named ``{attacked_stem}@{reference_stem}.png`` (as written by
``attack_eval.py --save_images``); the reference image is read from the clean crops.

    python scripts/eval_saved_images.py --images_dir results/lfw/ResNet/beta_3_0/images \
        --crops_root crops/lfw/112 --model ResNet=models/Resnet152/Resnet152-irse.pt
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle import paths  # noqa: E402
from boundstyle.data import read_bgr, fr_transform  # noqa: E402
from boundstyle.evaluation import pair_features  # noqa: E402
from boundstyle.fr_models import BACKBONE_TYPES, load_fr_model, input_size  # noqa: E402
from boundstyle.metrics import load_thresholds  # noqa: E402


def reference_path(crops_root, stem):
    person = stem.rsplit('_', 1)[0]
    return os.path.join(crops_root, person, f'{stem}.jpg')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images_dir', required=True)
    ap.add_argument('--crops_root', required=True)
    ap.add_argument('--model', required=True, help='NAME[:TYPE]=WEIGHTS')
    ap.add_argument('--thresholds', default=os.path.join(paths.DATA_DIR, 'thresholds.yaml'))
    ap.add_argument('--batch_size', type=int, default=128, help='pairs per forward pass (the original used 128)')
    args = ap.parse_args()

    name, weights = args.model.split('=', 1)
    name, backbone = name.split(':', 1) if ':' in name else (name, BACKBONE_TYPES[name])
    model = load_fr_model(backbone, weights)
    size = input_size(backbone)
    files = sorted(glob.glob(os.path.join(args.images_dir, '*@*.png')))
    sims = []
    with torch.no_grad():
        for i in range(0, len(files), args.batch_size):
            chunk = files[i:i + args.batch_size]
            adv = torch.stack([fr_transform(read_bgr(f)) for f in chunk]).cuda()
            ref_stems = [os.path.splitext(os.path.basename(f))[0].split('@')[1] for f in chunk]
            ref = torch.stack([fr_transform(read_bgr(reference_path(args.crops_root, s))) for s in ref_stems]).cuda()
            if adv.shape[-1] != size:
                adv = F.interpolate(adv, size=(size, size), mode='bilinear', align_corners=False)
            if ref.shape[-1] != size:
                ref = F.interpolate(ref, size=(size, size), mode='bilinear', align_corners=False)
            sims += F.cosine_similarity(*pair_features(model, adv, ref)).tolist()
    sims = np.array(sims)
    thresholds = load_thresholds(args.thresholds)[name]
    for fpr, th in sorted(thresholds.items(), reverse=True):
        print(f'{name}  FPR={fpr:<6} accuracy={100 * (sims >= th).mean():6.2f}%  ({int((sims >= th).sum())}/{len(sims)})')


if __name__ == '__main__':
    main()
