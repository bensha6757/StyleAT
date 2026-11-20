"""Repository-level checks: imports, configs, data files, vendored code hygiene."""
import importlib
import os
import random

import cv2
import numpy as np
import pytest
import yaml


@pytest.mark.parametrize('module', [
    'boundstyle.data', 'boundstyle.latents', 'boundstyle.metrics', 'boundstyle.generator', 'boundstyle.fr_models',
    'boundstyle.face_crop', 'boundstyle.attack', 'boundstyle.evaluation', 'boundstyle.inversion.projector',
    'boundstyle.inversion.pti', 'boundstyle.inversion.alignment', 'styleat.data', 'styleat.losses', 'styleat.pgd',
    'styleat.schedule', 'styleat.trainer'])
def test_modules_import(module):
    if module == 'boundstyle.inversion.alignment':
        pytest.importorskip('dlib')
    importlib.import_module(module)


@pytest.mark.parametrize('name', ['styleat_resnet.yaml', 'styleat_repvgg.yaml'])
def test_configs(repo_root, name):
    cfg = yaml.safe_load(open(os.path.join(repo_root, 'configs', name)))
    lam = cfg['loss_weights']
    assert sum(lam.values()) == pytest.approx(1.0)
    assert cfg['attack'] == {'beta': 3.0, 'alpha': 3.0, 'steps': 3}
    assert cfg['pgd'] == {'eps': 0.0941, 'steps': 2}
    assert (cfg['lr'], cfg['momentum'], cfg['weight_decay'], cfg['epochs'], cfg['batch_size_per_gpu']) == \
        (0.001, 0.9, 0.0001, 8, 4)
    assert cfg['train_latent_files'][0] == '150_init_w.pt'
    expected = {'styleat_resnet.yaml': ('ResNet', {'clean': 0.35, 'sem': 0.45, 'pix': 0.2}, 8),
                'styleat_repvgg.yaml': ('RepVGG', {'clean': 0.1, 'sem': 0.8, 'pix': 0.1}, 3)}[name]
    assert (cfg['backbone'], lam, cfg['anneal_epochs']) == expected


def test_pair_files(repo_root):
    from boundstyle.data import parse_lfw_pairs
    test = parse_lfw_pairs(os.path.join(repo_root, 'data/lfw/test_pairs.txt'))
    val = parse_lfw_pairs(os.path.join(repo_root, 'data/lfw/val_pairs.txt'))
    vgg = parse_lfw_pairs(os.path.join(repo_root, 'data/vggface/test_pairs.txt'))
    assert (len(test), len(val), len(vgg)) == (216, 462, 156)
    assert all(p[2] == 1 for p in test + val + vgg)
    ids = lambda ps: {p[0].split('/')[0] for p in ps}
    assert not ids(test) & ids(val)  # validation identities are disjoint from the test identities


def test_train_list(repo_root):
    from styleat.data import read_train_list
    id2paths = read_train_list(os.path.join(repo_root, 'data/msceleb/train_list.txt'))
    assert len(id2paths) == 52269
    assert all(len(v) == 2 for v in id2paths.values())


def test_train_pairs_padding_and_sampling(tmp_path):
    from styleat.data import TrainPairs
    lines = []
    for label in range(5):
        for k in range(3):
            rel = f'id{label}/{k}.jpg'
            os.makedirs(tmp_path / f'id{label}', exist_ok=True)
            cv2.imwrite(str(tmp_path / rel), np.full((112, 112, 3), 10 * k, np.uint8))
            lines.append(f'{rel} {label}')
    (tmp_path / 'list.txt').write_text('\n'.join(lines) + '\n')
    random.seed(0)
    ds = TrainPairs(str(tmp_path), str(tmp_path / 'list.txt'), batch_size=4)
    assert len(ds) == 8 and set(ds.ids) == set(range(5))
    for i in range(len(ds)):
        img1, img2, name1, label = ds[i]
        assert name1.startswith(f'id{label}/') and img1.shape == img2.shape == (3, 112, 112)


