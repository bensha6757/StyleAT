"""Tune one StyleGAN3 generator (PTI) on all images of a data split.

    python scripts/run_pti.py --aligned_dir work/aligned/lfw --latents_dir work/latents \
        --run_name lfw_test --out_dir work/generators --steps 350

The evaluation generators use ``--steps 350``; the training generator is the checkpoint saved after 125 passes
(``--steps 150 --save_every 25``, file ``*_pti_125.pt``).
Images without an optimised latent are skipped.
"""
import argparse
import glob
import os
import random
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle import paths  # noqa: E402
from boundstyle.generator import load_sg3_generator, load_generator, maybe_parallel  # noqa: E402
from boundstyle.inversion.pti import run_pti  # noqa: E402
from boundstyle.latents import load_latent  # noqa: E402


def pivot_files(steps):
    """Pivot files tried for each image, in order (as in the original PTI coach)."""
    return list(dict.fromkeys(['505_init_w.pt', f'{steps}_init_w.pt']))


class AlignedImages(Dataset):
    """Aligned 1024 px images with an optimised pivot.  With ``batch_size``, the list is padded with
    random repeats to a multiple of it (as in the original implementation)."""

    def __init__(self, aligned_dir, latents_dir, steps, batch_size=None):
        files = sorted(glob.glob(os.path.join(aligned_dir, '*.jpeg')))
        # aligned images are named by their latent key, with '/' flattened to '#' (see optimize_latents.py)
        self.items = [(os.path.splitext(os.path.basename(f))[0].replace('#', '/'), f) for f in files]
        names = pivot_files(steps)
        self.items = [(k, f) for k, f in self.items
                      if any(os.path.exists(os.path.join(latents_dir, k, n)) for n in names)]
        self.items.sort()  # (key, path), as the original dataset sorted (name, path) tuples
        if batch_size:
            self.items += random.choices(self.items, k=-len(self.items) % batch_size)
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        stem, path = self.items[i]
        return stem, self.tf(Image.open(path).convert('RGB'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--aligned_dir', required=True)
    ap.add_argument('--latents_dir', required=True)
    ap.add_argument('--run_name', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--latent_steps', type=int, default=505, help='which {N}_init_w.pt pivots to use')
    ap.add_argument('--batch_size', type=int, default=3, help='per GPU')
    ap.add_argument('--save_every', type=int, default=50)
    ap.add_argument('--resume', default=None, help='generator checkpoint to continue from')
    ap.add_argument('--resume_step', type=int, default=0)
    ap.add_argument('--sg3_pkl', default=os.path.join(paths.REPO_ROOT, 'pretrained_models',
                                                      'stylegan3-r-ffhq-1024x1024.pkl'))
    ap.add_argument('--seed', type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:  # list padding draws from Python's RNG; cuDNN must pick deterministic kernels
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    G = load_generator(args.resume, sg3_pkl=args.sg3_pkl) if args.resume else load_sg3_generator(args.sg3_pkl)
    G = maybe_parallel(G.to(device))
    bs = args.batch_size * max(1, torch.cuda.device_count())
    ds = AlignedImages(args.aligned_dir, args.latents_dir, args.latent_steps, batch_size=bs)
    print(f'{len(ds)} images (incl. padding)')
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    files = pivot_files(args.latent_steps)
    # keys have no extension; add one so that a dot inside a file stem is kept by load_latent's key derivation
    pivots = lambda names: torch.cat([load_latent(args.latents_dir, n + '.jpeg', filenames=files, keep_subdirs='/' in n)
                                      for n in names])
    run_pti(G, loader, pivots, args.out_dir, args.run_name, steps=args.steps, start_step=args.resume_step,
            save_every=args.save_every, device=device)


if __name__ == '__main__':
    main()
