"""Make a flat view of a nested image folder: ``root/id/img.jpg`` -> ``out/id#img.jpg`` (symlinks).

Needed for datasets whose file names repeat across identities (MS-Celeb-1M) before running
``sg3_tool.py align/encode``, which key their outputs by file name.  Then run
``optimize_latents.py --keep_subdirs`` so latents are stored per identity.

    python scripts/flatten_images.py --images_root datasets/msceleb --image_list lists/train.txt \
        --out_dir work/msceleb_flat        # writes work/msceleb_flat/list.txt as well
"""
import argparse
import os
import shutil

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images_root', required=True)
    ap.add_argument('--image_list', required=True, help='relative paths (first column if there is a label)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--copy', action='store_true', help='copy instead of symlinking')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    flat_names = []
    with open(args.image_list) as f:
        for line in f:
            if not line.strip():
                continue
            rel = line.split()[0]
            flat = rel.replace('/', '#')
            src, dst = os.path.abspath(os.path.join(args.images_root, rel)), os.path.join(args.out_dir, flat)
            if not os.path.lexists(dst):
                shutil.copyfile(src, dst) if args.copy else os.symlink(src, dst)
            flat_names.append(flat)
    with open(os.path.join(args.out_dir, 'list.txt'), 'w') as f:
        f.write('\n'.join(flat_names) + '\n')
    print(f'{len(flat_names)} images -> {args.out_dir}')
