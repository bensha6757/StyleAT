"""Run BoundStyle against a face-recognition model and report robust accuracy (TPR at a fixed FPR).

White-box example (T=30 and alpha=beta are the defaults):

    python scripts/attack_eval.py --target ResNet --target_weights models/Resnet152/Resnet152-irse.pt \
        --pairs_file data/lfw/test_pairs.txt --crops_root crops/lfw/112 \
        --latents_dir work/latents --generator work/generators/lfw_test_pti_350.pt \
        --beta 3.0 --out_dir results/lfw/ResNet/beta_3_0 --save_images

With the released artefacts, ``--dataset lfw`` (or ``vggface``) replaces ``--pairs_file``, ``--latents_dir`` and
``--generator``:

    python scripts/attack_eval.py --dataset lfw --target ResNet --target_weights models/Resnet152/Resnet152-irse.pt \
        --crops_root crops/lfw/112 --beta 3.0 --out_dir results/lfw/ResNet/beta_3_0

Adversarial training checkpoints are evaluated the same way, e.g.
``--target StyleAT-ResNet --target_backbone ResNet --target_weights release/checkpoints/styleat_resnet.pt``.
Transferability: add ``--eval NAME=WEIGHTS ...`` (backbone inferred from NAME, or ``NAME:TYPE=WEIGHTS``).

Pairs whose attacked image no longer contains a detectable face are excluded from the
accuracy and listed in ``excluded.txt``.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle import paths  # noqa: E402
from boundstyle.attack import BoundStyleAttack  # noqa: E402
from boundstyle.data import PairsDataset  # noqa: E402
from boundstyle.evaluation import robust_similarities  # noqa: E402
from boundstyle.face_crop import LandmarkDetector, TorchFaceCropper  # noqa: E402
from boundstyle.fr_models import BACKBONE_TYPES, input_size, load_fr_model  # noqa: E402
from boundstyle.generator import load_generator, maybe_parallel  # noqa: E402
from boundstyle.metrics import load_thresholds  # noqa: E402
from boundstyle.release import DATASETS, RELEASE_DIR, released_defaults, released_generator  # noqa: E402

FPRS = (0.01, 0.001)


def parse_eval_spec(spec):
    name, weights = spec.split('=', 1)
    if ':' in name:
        name, backbone = name.split(':', 1)
    elif name in BACKBONE_TYPES:
        backbone = BACKBONE_TYPES[name]
    else:
        raise SystemExit(f'--eval {spec}: unknown model name {name!r}; give its backbone type as NAME:TYPE=WEIGHTS '
                         f'(types: {", ".join(sorted(set(BACKBONE_TYPES.values())))})')
    return name, backbone, weights


class TimedAttack:
    """Wraps an attack and accumulates the wall-clock time of successful calls."""

    def __init__(self, attack):
        self.attack, self.seconds, self.images = attack, 0.0, 0

    def __getattr__(self, name):
        return getattr(self.attack, name)

    def __call__(self, latents, images, names):
        start = time.perf_counter()
        out = self.attack(latents, images, names)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds += time.perf_counter() - start
        self.images += len(names)
        return out


def generator_groups(args, model_names):
    """{generator path: [model names scored with it]}; the target's generator comes first."""
    if args.dataset is None or args.generator_given:
        return {args.generator: list(model_names)}
    groups = {}
    for name in model_names:
        g = released_generator(args.dataset, args.target, name, release_dir=args.release_dir)
        groups.setdefault(g, []).append(name)
    first = released_generator(args.dataset, args.target, release_dir=args.release_dir)
    return {first: groups.pop(first, [])} | groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', required=True, help='target model name (key in --thresholds)')
    ap.add_argument('--target_weights', required=True)
    ap.add_argument('--target_backbone', default=None, help='FaceX-Zoo backbone type (default: from name)')
    ap.add_argument('--eval', nargs='*', default=[], help='extra (transfer) models: NAME[:TYPE]=WEIGHTS')
    ap.add_argument('--dataset', choices=DATASETS, default=None,
                    help='evaluation set of the released artefacts: sets the defaults of --pairs_file, --latents_dir '
                         'and --generator')
    ap.add_argument('--release_dir', default=RELEASE_DIR, help='where the released artefacts were downloaded')
    ap.add_argument('--pairs_file', default=None, help='default: data/<dataset>/test_pairs.txt')
    ap.add_argument('--crops_root', required=True, help='clean crops at the target model input size')
    ap.add_argument('--latents_dir', default=None, help='default: <release_dir>/latents/<dataset>')
    ap.add_argument('--generator', default=None,
                    help='PTI-tuned generator (default: the released one for --dataset and --target, data/generators.yaml)')
    ap.add_argument('--sg3_pkl', default=os.path.join(paths.REPO_ROOT, 'pretrained_models',
                                                      'stylegan3-r-ffhq-1024x1024.pkl'))
    ap.add_argument('--beta', type=float, default=3.0, help='L2 bound of the W-space edit')
    ap.add_argument('--alpha', type=float, default=None, help='step size (default: beta)')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--zero_init', action='store_true', help='start from delta=0 (of shape [16, 512], i.e. per W+ layer) instead of a random point in W')
    ap.add_argument('--clean', action='store_true', help='no attack: clean accuracy only')
    ap.add_argument('--batch_size', type=int, default=7, help='per GPU')
    ap.add_argument('--thresholds', default=os.path.join(paths.DATA_DIR, 'thresholds.yaml'))
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--save_images', action='store_true')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--wall_clock_limit_s', type=float, default=None,
                    help="stop each batch's attack after this many seconds instead of after --steps")
    ap.add_argument('--measure_time', action='store_true', help='report the average attack time per image')
    args = ap.parse_args()
    args.generator_given = args.generator is not None
    if args.dataset:
        for key, value in released_defaults(args.dataset, args.target, args.release_dir).items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    if args.pairs_file is None:
        ap.error('pass --pairs_file or --dataset')
    if not args.clean and (args.generator is None or args.latents_dir is None):
        ap.error('pass --generator and --latents_dir, or --dataset')
    if args.seed is not None:  # a seeded run is only repeatable if cuDNN also picks its kernels deterministically
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda:0')
    thresholds = load_thresholds(args.thresholds)
    names = [args.target] + [s.split('=', 1)[0].split(':', 1)[0] for s in args.eval]
    missing = [n for n in names if n not in thresholds]
    if missing:  # checked up front: the thresholds are only needed after the (long) attack
        ap.error(f'no thresholds for {", ".join(missing)} in {args.thresholds}; calibrate them with '
                 f'scripts/calibrate_thresholds.py and add them there')

    if args.target_backbone is None and args.target not in BACKBONE_TYPES:
        ap.error(f'unknown --target {args.target!r}: pass its backbone type with --target_backbone')
    backbone = args.target_backbone or BACKBONE_TYPES[args.target]
    target = load_fr_model(backbone, args.target_weights, device=device)
    eval_models = {args.target: (target, backbone)}
    for spec in args.eval:
        name, bb, w = parse_eval_spec(spec)
        eval_models[name] = (load_fr_model(bb, w, device=device), bb)
    size = input_size(backbone)

    bs = args.batch_size * max(1, torch.cuda.device_count())
    loader = DataLoader(PairsDataset(args.crops_root, args.pairs_file), batch_size=bs, shuffle=False,
                        num_workers=4)
    scored = {name: (model, input_size(bb)) for name, (model, bb) in eval_models.items()}

    if args.clean:
        if args.seed is not None:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
        sims, excluded_all = robust_similarities(None, tqdm(loader), args.latents_dir, scored, device=device)
        timed = []
    else:
        detector, cropper = LandmarkDetector(), TorchFaceCropper(size)
        sims, excluded_all, timed = {}, [], []
        for gen_path, names in generator_groups(args, list(scored)).items():
            print(f'generator: {gen_path} -> {", ".join(names)}')
            G = maybe_parallel(load_generator(gen_path, sg3_pkl=args.sg3_pkl, device=device))
            attack = TimedAttack(BoundStyleAttack(
                target, G, detector, cropper, beta=args.beta,
                alpha=args.alpha if args.alpha is not None else args.beta, steps=args.steps,
                random_init=not args.zero_init, device=device, wall_clock_limit_s=args.wall_clock_limit_s))
            with_target = args.target in names
            save = None
            if args.save_images and with_target:
                save = lambda atk, kept: atk.save_last(os.path.join(args.out_dir, 'images'),
                                                       [k.replace('.jpg', '.png') for k in kept])
            if args.seed is not None:  # seeded after model construction, so --eval models don't shift the RNG
                torch.manual_seed(args.seed)
                np.random.seed(args.seed)
            group_sims, excluded = robust_similarities(
                attack, tqdm(loader), args.latents_dir, {n: scored[n] for n in names}, device=device, on_batch=save)
            sims.update(group_sims)
            if with_target:
                excluded_all, timed = excluded, [attack]
            del attack, G
            torch.cuda.empty_cache()
        sims = {name: sims[name] for name in scored}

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
    if args.measure_time and timed and timed[0].images:
        t = timed[0]
        timing = {'total_attack_time_s': t.seconds, 'total_attacked_images': t.images,
                  'avg_attack_time_ms_per_image': 1000.0 * t.seconds / t.images}
        with open(os.path.join(args.out_dir, 'timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(f"attack time: {timing['avg_attack_time_ms_per_image']:.1f} ms per image "
              f"({t.images} images, {t.seconds:.1f} s)")


if __name__ == '__main__':
    main()
