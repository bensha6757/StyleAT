"""Refine ReStyle-e4e latents into accurate W+ pivots (optimisation-based inversion).

For every image: FFHQ-align it with dlib (1024x1024, cached as JPEG in ``--aligned_dir``; the
same aligned images are the PTI targets), then run the LPIPS projector starting from its e4e
latent.  Results: ``{out_dir}/{stem}/{steps}_init_w.pt`` ([1, 16, 512]).

    python scripts/optimize_latents.py --images_root LFW --image_list lists/lfw_attack_images.txt \
        --e4e_dir work/e4e/lfw --aligned_dir work/aligned/lfw --out_dir work/latents
"""
import argparse
import json
import os
import random
import sys

import dlib
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle import paths  # noqa: E402
from boundstyle.generator import load_sg3_generator, maybe_parallel  # noqa: E402
from boundstyle.inversion.alignment import align_face  # noqa: E402
from boundstyle.inversion.projector import project, load_vgg16  # noqa: E402
from boundstyle.latents import latent_path, save_latent, latent_key  # noqa: E402
from torchvision import transforms  # noqa: E402

_TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])


def flat_name(key):
    """Latent key -> flat file name used for aligned images and e4e latents (``id/img`` -> ``id#img``)."""
    return key.replace('/', '#')


def align_all(images_root, names, aligned_dir, predictor_path, keep_subdirs, landmarks_dict=None):
    """Align raw images to 1024x1024 FFHQ crops; returns the latent keys of the aligned images."""
    predictor = dlib.shape_predictor(predictor_path)
    os.makedirs(aligned_dir, exist_ok=True)
    ok = []
    for name in tqdm(names, desc='align'):
        key = latent_key(name, keep_subdirs)
        out = os.path.join(aligned_dir, f'{flat_name(key)}.jpeg')
        if not os.path.exists(out):
            try:
                align_face(filepath=os.path.join(images_root, name), predictor=predictor, output_size=1024,
                           image_name=flat_name(key), landmarks_dict=landmarks_dict).save(out)
            except Exception as e:  # no face found by dlib
                print(f'alignment failed for {name}: {e}')
                continue
        ok.append(key)
    return ok


def load_aligned(aligned_dir, stem):
    """[3, 1024, 1024] tensor in [0, 255] (via the [-1, 1] normalisation used by PTI)."""
    x = _TO_TENSOR(Image.open(os.path.join(aligned_dir, f'{flat_name(stem)}.jpeg')).convert('RGB'))
    return (x + 1) / 2 * 255


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images_root', required=True, help='raw images root (Person/Person_0001.jpg)')
    ap.add_argument('--image_list', required=True, help='image paths relative to images_root, one per line')
    ap.add_argument('--e4e_dir', required=True, help='ReStyle-e4e latents ({name}.pt), see sg3_tool.py encode')
    ap.add_argument('--keep_subdirs', action='store_true',
                    help='key latents by relative path (id/img) instead of file stem; needed when file names '
                         'repeat across identities (MS-Celeb-1M). Aligned images and e4e latents are then '
                         'expected under flat names id#img.')
    ap.add_argument('--aligned_dir', required=True, help='cache for 1024px dlib-aligned images')
    ap.add_argument('--out_dir', required=True, help='where {stem}/{steps}_init_w.pt are written')
    ap.add_argument('--sg3_pkl', default=os.path.join(paths.REPO_ROOT, 'pretrained_models',
                                                      'stylegan3-r-ffhq-1024x1024.pkl'))
    ap.add_argument('--dlib_predictor', default=os.path.join(paths.REPO_ROOT, 'pretrained_models',
                                                             'shape_predictor_68_face_landmarks.dat'))
    ap.add_argument('--landmarks_json', default=None,
                    help='optional {relative_path: [[x, y], ...]} annotations used to pick the subject in '
                         'multi-face images (default: the face closest to the image centre)')
    ap.add_argument('--steps', type=int, default=505)
    ap.add_argument('--batch_size', type=int, default=3, help='per GPU')
    ap.add_argument('--seed', type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
    with open(args.image_list) as f:
        names = [line.split()[0] for line in f if line.strip()]  # first column (a label may follow)
    landmarks = json.load(open(args.landmarks_json)) if args.landmarks_json else None
    keys = align_all(args.images_root, names, args.aligned_dir, args.dlib_predictor, args.keep_subdirs, landmarks)
    todo = sorted(k for k in keys if not os.path.exists(latent_path(args.out_dir, k, args.steps))
                  and os.path.exists(os.path.join(args.e4e_dir, f'{flat_name(k)}.pt')))
    print(f'{len(todo)} images to invert')
    bs = args.batch_size * max(1, torch.cuda.device_count())
    # As in the original implementation: images in sorted order, and the last batch filled up with random
    # repeats.  The projector couples the images of a batch (shared noise maps, summed loss), so batch
    # composition matters; a repeated image's latent is overwritten by the copy in the last batch.
    todo += random.choices(todo, k=-len(todo) % bs) if todo else []

    device = torch.device('cuda')
    G = maybe_parallel(load_sg3_generator(args.sg3_pkl, device))
    for p in G.parameters():
        p.requires_grad_(False)
    vgg16 = load_vgg16(device)
    for i in tqdm(range(0, len(todo), bs), desc='project'):
        batch = todo[i:i + bs]
        targets = torch.stack([load_aligned(args.aligned_dir, s) for s in batch])
        init_ws = torch.stack([torch.load(os.path.join(args.e4e_dir, f'{flat_name(s)}.pt'), map_location='cpu')
                               for s in batch]).to(device)
        ws = project(G, targets, vgg16, device=device, num_steps=args.steps, initial_ws=init_ws)
        for s, w in zip(batch, ws):
            save_latent(w.unsqueeze(0), args.out_dir, s, args.steps)


if __name__ == '__main__':
    main()
