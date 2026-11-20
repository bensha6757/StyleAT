"""Convert a PTI generator saved as a whole pickled module into the release state-dict format,
and check that both produce identical images.

    python scripts/convert_generator.py --src model_tst_multi_id_350.pt --dst generators/lfw_test.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle import paths  # noqa: E402
from boundstyle.generator import load_generator  # noqa: E402
from boundstyle.inversion.pti import save_generator  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--sg3_pkl', default=os.path.join(paths.REPO_ROOT, 'pretrained_models',
                                                      'stylegan3-r-ffhq-1024x1024.pkl'))
    args = ap.parse_args()

    G_old = load_generator(args.src)
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    save_generator(G_old, args.dst)
    G_new = load_generator(args.dst, sg3_pkl=args.sg3_pkl)
    torch.manual_seed(0)
    with torch.no_grad():
        w = G_old.mapping(torch.randn(2, G_old.z_dim, device='cuda'), None)
        a = G_old.synthesis(w, noise_mode='const', force_fp32=True)
        b = G_new.synthesis(w, noise_mode='const', force_fp32=True)
    diff = (a - b).abs().max().item()
    print(f'max abs pixel difference (in [-1, 1] units): {diff:.3e}')
    if diff > 1e-5:
        sys.exit('MISMATCH: converted generator differs from the source')


if __name__ == '__main__':
    main()
