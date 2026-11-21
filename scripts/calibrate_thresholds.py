"""Calibrate verification thresholds for a model on LFW's standard 6,000 pairs (10 folds of 600).

    python scripts/calibrate_thresholds.py --model ResNet=models/Resnet152/Resnet152-irse.pt \
        --pairs_file datasets/lfw/pairs.txt --crops_root crops/lfw/112

Prints the thresholds at FPR 0.01 and 0.001 in the format of ``data/thresholds.yaml``.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle.evaluation import calibrate_thresholds  # noqa: E402
from boundstyle.fr_models import BACKBONE_TYPES, load_fr_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='NAME[:TYPE]=WEIGHTS')
    ap.add_argument('--pairs_file', required=True, help="LFW's pairs.txt")
    ap.add_argument('--crops_root', required=True)
    ap.add_argument('--batch_size', type=int, default=2048, help='as FaceX-Zoo test_lfw; lower it if it does not fit in GPU memory')
    args = ap.parse_args()

    name, weights = args.model.split('=', 1)
    name, backbone = name.split(':', 1) if ':' in name else (name, BACKBONE_TYPES[name])
    res = calibrate_thresholds(load_fr_model(backbone, weights), args.pairs_file, args.crops_root,
                               batch_size=args.batch_size)
    print(f"{name}: {{0.01: {res[0]['threshold']}, 0.001: {res[1]['threshold']}}}")
    for r in res:
        print(f"  FPR target {r['fpr_threshold']}: threshold={r['threshold']:.6f} (fpr={r['fpr']:.4f}, tpr={r['tpr']:.4f})")


if __name__ == '__main__':
    main()
