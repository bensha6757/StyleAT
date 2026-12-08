"""Defaults for evaluating with the released artefacts (layout of the README's download snippet)."""
import os

import yaml

from boundstyle import paths

RELEASE_DIR = os.path.join(paths.REPO_ROOT, 'release')
GENERATORS_FILE = os.path.join(paths.DATA_DIR, 'generators.yaml')
DATASETS = ('lfw', 'vggface')


def _table(dataset, generators_file):
    with open(generators_file) as f:
        table = yaml.safe_load(f)
    if dataset not in table:
        raise KeyError(f'unknown evaluation set {dataset!r}; known: {sorted(table)}')
    return table[dataset]


def released_generator(dataset, attacked, evaluated=None, release_dir=RELEASE_DIR, generators_file=GENERATORS_FILE):
    """Released generator for attacks on ``attacked`` scored on ``evaluated`` (default: the attacked model itself)
    with the images of ``dataset``; see ``data/generators.yaml`` for the lookup order."""
    entry = _table(dataset, generators_file)
    evaluated = evaluated or attacked
    name = None
    for p in entry.get('pairs') or []:
        if p['attacked'] == attacked and p['evaluated'] == evaluated:
            name = p['generator']
            break
    if name is None:
        models = entry.get('models') or {}
        name = models.get(attacked) or models.get(evaluated) or entry['default']
    return os.path.join(release_dir, 'generators', name)


def released_defaults(dataset, target, release_dir=RELEASE_DIR, generators_file=GENERATORS_FILE):
    """Pairs file, latents and (white-box) generator of an evaluation set."""
    return {'pairs_file': os.path.join(paths.DATA_DIR, dataset, 'test_pairs.txt'),
            'latents_dir': os.path.join(release_dir, 'latents', dataset),
            'generator': released_generator(dataset, target, release_dir=release_dir, generators_file=generators_file)}
