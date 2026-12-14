"""Defaults used by ``attack_eval.py --dataset`` (released pairs, latents and generators)."""
import importlib.util
import os
from types import SimpleNamespace

import pytest
import yaml

from boundstyle import paths
from boundstyle.fr_models import BACKBONE_TYPES
from boundstyle.release import DATASETS, GENERATORS_FILE, released_defaults, released_generator

RELEASED_GENERATORS = {'lfw_test.pt', 'vggface_test.pt', 'lfw_val.pt', 'msceleb_train.pt'}
MODELS = set(BACKBONE_TYPES) | {'StyleAT-ResNet', 'StyleAT-RepVGG'}


def gen(dataset, attacked, evaluated=None):
    return os.path.basename(released_generator(dataset, attacked, evaluated, release_dir='rel'))


def test_generator_table_is_well_formed():
    table = yaml.safe_load(open(GENERATORS_FILE))
    assert set(table) == set(DATASETS)
    for dataset, entry in table.items():
        assert entry['default'] in RELEASED_GENERATORS
        assert set(entry.get('models') or {}) <= MODELS
        assert set((entry.get('models') or {}).values()) <= RELEASED_GENERATORS
        for p in entry.get('pairs') or []:
            assert {p['attacked'], p['evaluated']} <= MODELS and p['generator'] in RELEASED_GENERATORS
        assert os.path.isfile(os.path.join(paths.DATA_DIR, dataset, 'test_pairs.txt'))


def test_lookup_order(tmp_path):
    table = tmp_path / 'g.yaml'
    table.write_text('s:\n  default: a.pt\n  models: {X: x.pt}\n  pairs:\n    - {attacked: Y, evaluated: Z, generator: p.pt}\n')
    g = lambda a, e=None: os.path.basename(released_generator('s', a, e, release_dir='r', generators_file=str(table)))
    assert g('Y', 'Z') == 'p.pt'          # pair entry first
    assert g('X') == g('X', 'W') == 'x.pt'  # then the attacked model
    assert g('W', 'X') == 'x.pt'           # then the evaluated model
    assert g('W') == g('Y') == g('Z', 'Y') == 'a.pt'
    with pytest.raises(KeyError):
        released_generator('t', 'X', generators_file=str(table))


def test_released_generator_choices():
    for a in MODELS:
        for e in MODELS:
            assert gen('lfw', a, e) == 'lfw_test.pt'
    for a in MODELS:
        for e in MODELS:
            expect = ('lfw_test.pt' if {a, e} & {'MagFace', 'ArcFace'} or (a, e) == ('RepVGG', 'StyleAT-RepVGG')
                      else 'vggface_test.pt')
            assert gen('vggface', a, e) == expect, (a, e)


@pytest.mark.parametrize('dataset', DATASETS)
def test_released_defaults_layout(dataset):
    d = released_defaults(dataset, 'ResNet', release_dir='rel')
    assert d['pairs_file'] == os.path.join(paths.DATA_DIR, dataset, 'test_pairs.txt')
    assert d['latents_dir'] == os.path.join('rel', 'latents', dataset)
    assert os.path.basename(d['generator']) in RELEASED_GENERATORS


def _attack_eval():
    spec = importlib.util.spec_from_file_location('attack_eval', os.path.join(paths.REPO_ROOT, 'scripts', 'attack_eval.py'))
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as e:  # pragma: no cover
        pytest.skip(f'attack_eval imports unavailable: {e}')
    return mod


def test_generator_groups():
    mod = _attack_eval()
    args = SimpleNamespace(dataset='vggface', generator_given=False, target='ResNet', release_dir='rel',
                           generator=os.path.join('rel', 'generators', 'vggface_test.pt'))
    groups = mod.generator_groups(args, ['ResNet', 'SwinTransformer', 'MagFace', 'ArcFace'])
    assert [(os.path.basename(k), v) for k, v in groups.items()] == [
        ('vggface_test.pt', ['ResNet', 'SwinTransformer']), ('lfw_test.pt', ['MagFace', 'ArcFace'])]
    args.target = 'MagFace'
    groups = mod.generator_groups(args, ['MagFace', 'ResNet'])
    assert [(os.path.basename(k), v) for k, v in groups.items()] == [('lfw_test.pt', ['MagFace', 'ResNet'])]
    args.target, args.generator_given, args.generator = 'ResNet', True, 'mine.pt'
    assert mod.generator_groups(args, ['ResNet', 'MagFace']) == {'mine.pt': ['ResNet', 'MagFace']}
    args.dataset, args.generator_given = None, False
    assert mod.generator_groups(args, ['ResNet', 'MagFace']) == {'mine.pt': ['ResNet', 'MagFace']}


def test_timed_attack_counts_only_successful_calls():
    mod = _attack_eval()

    class Atk:
        device = 'cpu'
        def __call__(self, latents, images, names):
            if 'bad' in names:
                raise RuntimeError('crop')
            return images, None

    t = mod.TimedAttack(Atk())
    t(None, [1, 2], ['a', 'b'])
    with pytest.raises(RuntimeError):
        t(None, [1], ['bad'])
    assert t.images == 2 and t.seconds >= 0 and t.device == 'cpu'
