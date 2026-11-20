"""Run BoundStyle against a face-recognition model and report robust accuracy (TPR at a fixed FPR).

White-box example (paper setting: T=30, alpha=beta):

    python scripts/attack_eval.py --target ResNet --target_weights models/Resnet152-irse.pt \
        --pairs_file data/lfw/test_pairs.txt --crops_root crops/lfw/112 \
        --latents_dir work/latents --generator generators/lfw_test.pt \
        --beta 3.0 --out_dir results/lfw/ResNet/beta_3_0 --save_images

Adversarial training checkpoints are evaluated the same way, e.g.
``--target StyleAT-ResNet --target_backbone ResNet --target_weights checkpoints/styleat_resnet.pt``.
Transferability: add ``--eval NAME=WEIGHTS ...`` (backbone inferred from NAME, or ``NAME:TYPE=WEIGHTS``).

Pairs whose attacked image no longer contains a detectable face are excluded from the
accuracy and listed in ``excluded.txt``.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle import paths  # noqa: E402
from boundstyle.attack import BoundStyleAttack, CropFailure  # noqa: E402
from boundstyle.data import PairsDataset  # noqa: E402
from boundstyle.face_crop import LandmarkDetector, TorchFaceCropper  # noqa: E402
from boundstyle.fr_models import BACKBONE_TYPES, input_size, load_fr_model, extract_features  # noqa: E402
from boundstyle.generator import load_generator, maybe_parallel  # noqa: E402
from boundstyle.latents import load_latent  # noqa: E402
from boundstyle.metrics import load_thresholds  # noqa: E402

FPRS = (0.01, 0.001)


def parse_eval_spec(spec):
    name, weights = spec.split('=', 1)
    if ':' in name:
        name, backbone = name.split(':', 1)
    else:
        backbone = BACKBONE_TYPES[name]
    return name, backbone, weights


def resize(x, size):
    return x if x.shape[-1] == size else F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)


def attack_batch(attack, latents_dir, img1, names1, keys):
    """Attack a batch, dropping pairs whose generated face cannot be detected.

    Returns (kept indices, adversarial images, excluded keys)."""
    keep = list(range(len(names1)))
    excluded = []
    while keep:
        try:
            lat = torch.cat([load_latent(latents_dir, names1[i]) for i in keep]).to(attack.device)
            adv, _ = attack(lat, img1[keep], [names1[i] for i in keep])
            return keep, adv, excluded
        except CropFailure as e:
            excluded.append(keys[keep[e.index]])
            keep.pop(e.index)
    return [], None, excluded


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', required=True, help='target model name (key in --thresholds)')
    ap.add_argument('--target_weights', required=True)
    ap.add_argument('--target_backbone', default=None, help='FaceX-Zoo backbone type (default: from name)')
    ap.add_argument('--eval', nargs='*', default=[], help='extra (transfer) models: NAME[:TYPE]=WEIGHTS')
    ap.add_argument('--pairs_file', required=True)
    ap.add_argument('--crops_root', required=True, help='clean crops at the target model input size')
    ap.add_argument('--latents_dir', required=False)
    ap.add_argument('--generator', required=False, help='PTI-tuned generator for this split')
    ap.add_argument('--sg3_pkl', default=os.path.join(paths.REPO_ROOT, 'pretrained_models',
                                                      'stylegan3-r-ffhq-1024x1024.pkl'))
    ap.add_argument('--beta', type=float, default=3.0, help='L2 bound of the W-space edit')
    ap.add_argument('--alpha', type=float, default=None, help='step size (default: beta)')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--zero_init', action='store_true', help='start from delta=0 instead of a random point')
    ap.add_argument('--clean', action='store_true', help='no attack: clean accuracy only')
    ap.add_argument('--batch_size', type=int, default=7, help='per GPU')
    ap.add_argument('--thresholds', default=os.path.join(paths.DATA_DIR, 'thresholds.yaml'))
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--save_images', action='store_true')
    ap.add_argument('--seed', type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda:0')
    thresholds = load_thresholds(args.thresholds)

    backbone = args.target_backbone or BACKBONE_TYPES[args.target]
    target = load_fr_model(backbone, args.target_weights, device=device)
    eval_models = {args.target: (target, backbone)}
    for spec in args.eval:
        name, bb, w = parse_eval_spec(spec)
        eval_models[name] = (load_fr_model(bb, w, device=device), bb)
    size = input_size(backbone)

    attack = None
    if not args.clean:
        G = maybe_parallel(load_generator(args.generator, sg3_pkl=args.sg3_pkl, device=device))
        attack = BoundStyleAttack(target, G, LandmarkDetector(), TorchFaceCropper(size), beta=args.beta,
                                  alpha=args.alpha if args.alpha is not None else args.beta, steps=args.steps,
                                  random_init=not args.zero_init, device=device)

    bs = args.batch_size * max(1, torch.cuda.device_count())
    loader = DataLoader(PairsDataset(args.crops_root, args.pairs_file), batch_size=bs, shuffle=False,
                        num_workers=4)
    sims = {name: [] for name in eval_models}
    excluded_all = []
    for img1, img2, keys, names1 in tqdm(loader):
        img1, img2 = img1.to(device), img2.to(device)
        if args.clean:
            keep, adv = list(range(len(keys))), img1
        else:
            keep, adv, excluded = attack_batch(attack, args.latents_dir, img1, list(names1), list(keys))
            excluded_all += excluded
            if not keep:
                continue
            if args.save_images:
                attack.save_last(os.path.join(args.out_dir, 'images'),
                                 [keys[i].replace('.jpg', '.png') for i in keep])
        with torch.no_grad():
            for name, (model, bb) in eval_models.items():
                s = input_size(bb)
                f_adv = extract_features(model, resize(adv, s))
                f_ref = extract_features(model, resize(img2[keep], s))
                for i, v in zip(keep, F.cosine_similarity(f_adv, f_ref).tolist()):
                    sims[name].append((keys[i].replace('.jpg', ''), v))

    rows = []
    for name, lst in sims.items():
        with open(os.path.join(args.out_dir, f'similarities_{name}.tsv'), 'w') as f:
            f.write('pair\tcosine_similarity\n' + ''.join(f'{k}\t{v:.6f}\n' for k, v in lst))
        values = np.array([v for _, v in lst])
        for fpr in FPRS:
            th = thresholds[name][fpr]
            correct = int((values >= th).sum())
            rows.append({'target': args.target, 'eval_model': name, 'beta': 0.0 if args.clean else args.beta,
                         'fpr': fpr, 'threshold': th, 'correct': correct, 'total': len(values),
                         'accuracy': round(100.0 * correct / max(1, len(values)), 2)})
    with open(os.path.join(args.out_dir, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, 'excluded.txt'), 'w') as f:
        f.write(''.join(f'{k}\n' for k in excluded_all))
    with open(os.path.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    for r in rows:
        print(f"{r['eval_model']:>16s}  FPR={r['fpr']:<6}  acc={r['accuracy']:6.2f}%  ({r['correct']}/{r['total']})")
    if excluded_all:
        print(f'{len(excluded_all)} pairs excluded (no face detected after the attack)')


if __name__ == '__main__':
    main()
