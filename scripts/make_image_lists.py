"""Derive preprocessing image lists from a pairs file.

    python scripts/make_image_lists.py data/lfw/test_pairs.txt work/lists/lfw

writes ``all.txt`` (every image in the pairs: needs a face crop) and ``attacked.txt`` (the
first image of every pair: needs a latent; only these images are edited by the attack).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle.data import parse_lfw_pairs  # noqa: E402

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pairs = parse_lfw_pairs(sys.argv[1])
    os.makedirs(sys.argv[2], exist_ok=True)
    everything = sorted({n for p in pairs for n in p[:2]})
    attacked = sorted({p[0] for p in pairs})
    for fname, names in (('all.txt', everything), ('attacked.txt', attacked)):
        with open(os.path.join(sys.argv[2], fname), 'w') as f:
            f.write('\n'.join(names) + '\n')
    print(f'{len(everything)} images, {len(attacked)} to invert -> {sys.argv[2]}')
