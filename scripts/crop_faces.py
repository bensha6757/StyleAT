"""Detect, align and crop faces for the face-recognition models (FaceX-Zoo ArcFace crop).

    python scripts/crop_faces.py --images_root datasets/lfw --image_list work/lists/lfw/all.txt \
        --out_dir crops/lfw/112 --size 112            # use --size 224 for SwinTransformer

``image_list`` holds paths relative to ``images_root`` (``Person/Person_0001.jpg``), one per line.
Images in which no face is found are listed in ``{out_dir}/failed.txt``.

``--landmarks_file`` (e.g. ``data/lfw/landmarks_112.txt``) gives precomputed 106-point landmarks
(``Person/Person_0001.jpg x1 y1 ... x106 y106`` per line); listed images are cropped with them instead of
running the detector. With the files in ``data/`` the crops match the released evaluation crops exactly.
"""
import argparse
import json
import os
import sys

import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from boundstyle.face_crop import LandmarkDetector, NumpyFaceCropper, FaceNotDetected  # noqa: E402


def load_landmarks_file(path):
    """{relative_path: [212 floats]} from a "path x1 y1 ... x106 y106" text file (lines starting with # ignored)."""
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith('#'):
                continue
            if len(parts) != 213:
                raise ValueError(f'{path}: expected a path and 212 numbers, got {len(parts)} fields: {line[:80]}')
            out[parts[0]] = [float(v) for v in parts[1:]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images_root', required=True)
    ap.add_argument('--image_list', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--size', type=int, default=112, choices=[112, 224])
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--landmarks_json', default=None,
                    help='optional {relative_path: [[x, y], ...]} annotations used to pick the subject in '
                         'multi-face images (default: the face closest to the image centre)')
    ap.add_argument('--landmarks_file', default=None,
                    help='precomputed landmarks ("relative_path x1 y1 ... x106 y106" per line); images listed '
                         'there are cropped with them instead of being detected')
    args = ap.parse_args()
    gold = json.load(open(args.landmarks_json)) if args.landmarks_json else {}
    known = load_landmarks_file(args.landmarks_file) if args.landmarks_file else {}

    detector = LandmarkDetector() if not known else None
    cropper = NumpyFaceCropper(args.size)
    with open(args.image_list) as f:
        names = [line.strip() for line in f if line.strip()]
    failed = []
    for name in tqdm(names):
        out = os.path.join(args.out_dir, name)
        if os.path.exists(out) and not args.overwrite:
            continue
        image = cv2.imdecode(np.fromfile(os.path.join(args.images_root, name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if name in known:
            lms = known[name]
        else:
            detector = detector or LandmarkDetector()
            try:
                lms = detector(image, is_rgb=False, reference_points=gold.get(name))
            except FaceNotDetected:
                failed.append(name)
                continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cv2.imwrite(out, cropper(image, lms))
    if failed:
        with open(os.path.join(args.out_dir, 'failed.txt'), 'w') as f:
            f.write('\n'.join(failed) + '\n')
    print(f'cropped {len(names) - len(failed)} / {len(names)} images into {args.out_dir}')


if __name__ == '__main__':
    main()
