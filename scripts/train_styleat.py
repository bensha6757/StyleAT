"""Adversarially train a face-recognition backbone with StyleAT.

    python scripts/train_styleat.py --config configs/styleat_resnet.yaml

Every path in the config can be overridden from the command line, e.g.
``--set out_dir=runs/resnet train_crops=/data/msceleb/112``.  See ``configs/`` and the README.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from styleat.trainer import StyleATTrainer  # noqa: E402


def apply_overrides(cfg, items):
    for item in items or []:
        key, value = item.split('=', 1)
        node = cfg
        *parents, leaf = key.split('.')
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config entries')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--no_validation', action='store_true', help='skip the half-epoch LFW validation')
    ap.add_argument('--resume', default=None, help='checkpoint written by a previous run (e.g. runs/r1/Epoch_3.pt); training continues '
                    'after the last epoch it completed')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = apply_overrides(yaml.safe_load(f), args.set)
    if args.no_validation:
        cfg['validation'] = None
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.makedirs(cfg['out_dir'], exist_ok=True)
    with open(os.path.join(cfg['out_dir'], 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)
    trainer = StyleATTrainer(cfg)
    trainer.fit(start_epoch=trainer.resume(args.resume) if args.resume else 0)


if __name__ == '__main__':
    main()
