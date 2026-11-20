"""Calibrate verification thresholds for a model on LFW's standard 6,000 pairs (10 folds of 600).

    python scripts/calibrate_thresholds.py --model ResNet=models/Resnet152-irse.pt \
        --pairs_file LFW/pairs.txt --crops_root crops/lfw/112

Prints the thresholds at FPR 0.01 and 0.001 in the format of ``data/thresholds.yaml``.
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle.data import parse_lfw_pairs, read_bgr, fr_transform  # noqa: E402
from boundstyle.fr_models import BACKBONE_TYPES, load_fr_model, extract_features  # noqa: E402
from boundstyle.metrics import threshold_at_fpr  # noqa: E402


class Images(Dataset):
    def __init__(self, root, names):
        self.root, self.names = root, names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return fr_transform(read_bgr(os.path.join(self.root, self.names[i])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='NAME[:TYPE]=WEIGHTS')
    ap.add_argument('--pairs_file', required=True, help="LFW's pairs.txt")
    ap.add_argument('--crops_root', required=True)
    ap.add_argument('--batch_size', type=int, default=256)
    args = ap.parse_args()

    name, weights = args.model.split('=', 1)
    name, backbone = name.split(':', 1) if ':' in name else (name, BACKBONE_TYPES[name])
    model = load_fr_model(backbone, weights)
    pairs = parse_lfw_pairs(args.pairs_file)
    names = sorted({n for p in pairs for n in p[:2]})
    feats = {}
    with torch.no_grad():
        loader = DataLoader(Images(args.crops_root, names), batch_size=args.batch_size, num_workers=4)
        i = 0
        for batch in loader:
            for f in extract_features(model, batch.cuda()).cpu().numpy():
                feats[names[i]] = f
                i += 1
    scores = [float(feats[a] @ feats[b]) for a, b, _ in pairs]
    labels = [y for _, _, y in pairs]
    folds = [i // 600 for i in range(len(pairs))]
    res = threshold_at_fpr(scores, labels, folds, fpr_targets=(0.01, 0.001))
    print(f"{name}: {{0.01: {res[0]['threshold']}, 0.001: {res[1]['threshold']}}}")
    for r in res:
        print(f"  FPR target {r['fpr_threshold']}: threshold={r['threshold']:.6f} (fpr={r['fpr']:.4f}, tpr={r['tpr']:.4f})")


if __name__ == '__main__':
    main()
